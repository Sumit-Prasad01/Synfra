"""Abstract BaseGenerator interface, seeding helper, and sanity-filtered sampling utilities."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.evaluation.sanity import invalid_mask, pass_rate, violation_counts


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) RNGs and enable Ampere TF32 matmul."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def unwrap_columns_schema(schema: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Accept either full schema.json ({'meta': ..., 'columns': ...}) or bare per-column dict."""
    if "columns" in schema and isinstance(schema["columns"], dict) and "meta" in schema:
        return schema["columns"]
    return schema


class BaseGenerator(ABC):
    """Common interface for tabular synthetic fraud generators (CTGAN, TVAE, TabDDPM)."""

    @abstractmethod
    def fit(self, df: pd.DataFrame, schema: dict[str, Any], seed: int) -> "BaseGenerator":
        """Fit generator on training feature rows only (no TransactionID, TransactionDT, isFraud)."""

    @abstractmethod
    def sample(self, n: int) -> pd.DataFrame:
        """Sample ``n`` synthetic rows with the same columns and dtypes as training ``df``."""

    @abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist fitted generator artifacts to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseGenerator":
        """Reload a persisted generator from disk."""


def sample_valid(
    generator: BaseGenerator,
    n: int,
    schema: dict[str, Any],
    max_rounds: int = 5,
    oversample_factor: float = 1.25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sample ``n`` valid synthetic rows, recording **pre-filter** sanity pass rate.

    Filters rows breaking ``sanity.invalid_mask(df, schema)`` and tops up up to ``max_rounds``.
    Returns ``(valid_df, stats)`` where ``stats['pre_filter_pass_rate']`` is computed on the
    initial unfiltered batch (or across all raw sampled rows).
    """
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}.")
    if n == 0:
        cols = list(unwrap_columns_schema(schema).keys())
        return pd.DataFrame(columns=cols), {
            "requested": 0,
            "raw_sampled": 0,
            "valid_kept": 0,
            "rounds": 0,
            "pre_filter_pass_rate": float("nan"),
            "initial_pass_rate": float("nan"),
            "violations": {},
        }

    kept_parts: list[pd.DataFrame] = []
    n_kept = 0
    total_raw = 0
    total_valid_raw = 0
    initial_pass_rate: float | None = None
    agg_violations: dict[str, int] = {
        "null": 0,
        "out_of_range": 0,
        "negative_transaction_amt": 0,
        "non_integer": 0,
        "invalid_category": 0,
    }
    rounds = 0

    for round_idx in range(1, max_rounds + 1):
        rounds = round_idx
        need = n - n_kept
        batch_n = need if round_idx == 1 else max(need, int(np.ceil(need * oversample_factor)))
        raw = generator.sample(batch_n)
        bad = invalid_mask(raw, schema)
        v_counts = violation_counts(raw, schema)
        for k, v in v_counts.items():
            agg_violations[k] = agg_violations.get(k, 0) + v

        if initial_pass_rate is None:
            initial_pass_rate = pass_rate(raw, schema)

        total_raw += len(raw)
        valid_batch = raw.loc[~bad]
        total_valid_raw += len(valid_batch)

        if len(valid_batch) > 0:
            kept_parts.append(valid_batch)
            n_kept += len(valid_batch)
        if n_kept >= n:
            break

    valid_df = (
        pd.concat(kept_parts, ignore_index=True).iloc[:n].reset_index(drop=True)
        if kept_parts
        else pd.DataFrame(columns=list(unwrap_columns_schema(schema).keys()))
    )
    if len(valid_df) < n:
        raise RuntimeError(
            f"sample_valid could only collect {len(valid_df)}/{n} valid rows after {max_rounds} rounds "
            f"(pre-filter pass rate={total_valid_raw / max(total_raw, 1):.4f})."
        )

    stats = {
        "requested": int(n),
        "raw_sampled": int(total_raw),
        "valid_kept": int(len(valid_df)),
        "rounds": int(rounds),
        "initial_pass_rate": float(initial_pass_rate) if initial_pass_rate is not None else float("nan"),
        "pre_filter_pass_rate": float(total_valid_raw / max(total_raw, 1)),
        "violations": agg_violations,
    }
    return valid_df, stats


def slice_nested_ratios(
    synthetic_df: pd.DataFrame,
    n_train_fraud: int,
    ratios: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> dict[float, pd.DataFrame]:
    """Return nested slices (0.5x ⊂ 1.0x ⊂ 2.0x) from a single largest synthetic pool."""
    if not ratios:
        return {}
    max_needed = max(int(round(r * n_train_fraud)) for r in ratios)
    if len(synthetic_df) < max_needed:
        raise ValueError(
            f"Synthetic pool has {len(synthetic_df)} rows, need at least {max_needed} for ratios={ratios}."
        )
    return {
        float(r): synthetic_df.iloc[: int(round(r * n_train_fraud))].copy().reset_index(drop=True)
        for r in sorted(ratios)
    }
