"""Domain sanity checks for synthetic fraud records against train-only schema.json."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _unwrap_columns_schema(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Accept either full schema.json ({'meta': ..., 'columns': ...}) or bare per-column dict."""
    if "columns" in schema and isinstance(schema["columns"], dict) and "meta" in schema:
        return schema["columns"]
    return schema


def violation_counts(df: pd.DataFrame, schema: dict[str, Any]) -> dict[str, int]:
    """Count rows violating each sanity rule type (null, range, negative_amt, integer, category)."""
    cols_schema = _unwrap_columns_schema(schema)
    counts = {
        "null": 0,
        "out_of_range": 0,
        "negative_transaction_amt": 0,
        "non_integer": 0,
        "invalid_category": 0,
    }
    if len(df) == 0:
        return counts

    null_mask = pd.Series(False, index=df.index)
    range_mask = pd.Series(False, index=df.index)
    neg_amt_mask = pd.Series(False, index=df.index)
    non_int_mask = pd.Series(False, index=df.index)
    bad_cat_mask = pd.Series(False, index=df.index)

    for col, rule in cols_schema.items():
        if col not in df.columns:
            raise ValueError(f"Column '{col}' required by schema is missing from DataFrame.")
        x = df[col]
        if rule["type"] == "categorical":
            valid = {str(c) for c in rule["categories"]}
            is_null = x.isna()
            null_mask |= is_null
            bad_cat_mask |= is_null | ~x.astype(str).isin(valid)
            continue

        v = pd.to_numeric(x, errors="coerce")
        is_null = v.isna() | ~np.isfinite(v.to_numpy(dtype="float64", na_value=np.nan))
        null_mask |= is_null
        range_mask |= v.notna() & ((v < rule["min"]) | (v > rule["max"]))
        if rule.get("integer"):
            non_int_mask |= v.notna() & np.isfinite(v.to_numpy(dtype="float64", na_value=np.nan)) & ~np.isclose(v % 1, 0.0, atol=1e-6)
        if col == "TransactionAmt":
            neg_amt_mask |= v.notna() & (v < 0)

    counts["null"] = int(null_mask.sum())
    counts["out_of_range"] = int(range_mask.sum())
    counts["negative_transaction_amt"] = int(neg_amt_mask.sum())
    counts["non_integer"] = int(non_int_mask.sum())
    counts["invalid_category"] = int(bad_cat_mask.sum())
    return counts


def invalid_mask(df: pd.DataFrame, schema: dict[str, Any]) -> pd.Series:
    """Return boolean Series: True for rows breaking any train-schema domain rule.

    Rules:
      - categorical: must be non-null and in train ``categories``
      - numeric: must be finite non-null and within train ``[min, max]``
      - integer numeric: must satisfy ``v % 1 == 0`` (within 1e-6)
      - ``TransactionAmt``: must be ``>= 0``
    Negative values in other columns (e.g. ``D*``) are allowed when train ``min < 0``.
    """
    cols_schema = _unwrap_columns_schema(schema)
    bad = pd.Series(False, index=df.index)
    for col, rule in cols_schema.items():
        if col not in df.columns:
            raise ValueError(f"Column '{col}' required by schema is missing from DataFrame.")
        x = df[col]
        if rule["type"] == "categorical":
            valid = {str(c) for c in rule["categories"]}
            bad |= x.isna() | ~x.astype(str).isin(valid)
            continue
        v = pd.to_numeric(x, errors="coerce")
        v_np = v.to_numpy(dtype="float64", na_value=np.nan)
        bad |= v.isna() | ~np.isfinite(v_np) | (v < rule["min"]) | (v > rule["max"])
        if rule.get("integer"):
            bad |= v.notna() & np.isfinite(v_np) & ~np.isclose(v % 1, 0.0, atol=1e-6)
        if col == "TransactionAmt":
            bad |= v.notna() & (v < 0)
    return bad


def pass_rate(df: pd.DataFrame, schema: dict[str, Any]) -> float:
    """Return fraction of rows passing all domain sanity rules (NaN if df is empty)."""
    if len(df) == 0:
        return float("nan")
    return float(1.0 - invalid_mask(df, schema).mean())
