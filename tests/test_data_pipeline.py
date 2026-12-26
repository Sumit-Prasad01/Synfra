"""Unit and integration tests for Phase 1.1 data loading and preprocessing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_splits import check as verify_splits_check
from src.config import (
    CORR_THRESHOLD,
    FREQ_ENCODE_COLS,
    ID_COL,
    MAX_FEATURES,
    MIN_FEATURES,
    MISSING_SENTINEL,
    PROTECTED_COLS,
    TARGET_COL,
    TIME_COL,
    UNKNOWN_SENTINEL,
)
from src.data_pipeline.loader import (
    chronological_split,
    downcast_numeric,
    load_ieee_cis,
    make_fixture,
    make_fixture_raw_pair,
)
from src.data_pipeline.preprocessor import FraudPreprocessor, run_pipeline


def test_left_join_preserves_row_count_and_rejects_test_csv(tmp_path: Path) -> None:
    tx_df, id_df = make_fixture_raw_pair(n=600, seed=7)
    tx_path = tmp_path / "train_transaction.csv"
    id_path = tmp_path / "train_identity.csv"
    tx_df.to_csv(tx_path, index=False)
    id_df.to_csv(id_path, index=False)

    merged = load_ieee_cis(tx_path, id_path, downcast=True)
    assert len(merged) == len(tx_df)
    assert pd.api.types.is_integer_dtype(merged[ID_COL])
    assert pd.api.types.is_integer_dtype(merged[TIME_COL])
    assert pd.api.types.is_integer_dtype(merged[TARGET_COL])

    bad_path = tmp_path / "test_transaction.csv"
    tx_df.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="test_"):
        load_ieee_cis(bad_path, id_path)


def test_downcast_keeps_id_and_dt_as_integers() -> None:
    df = pd.DataFrame(
        {
            ID_COL: np.array([2987000, 2987001, 2987002], dtype="int64"),
            TIME_COL: np.array([86400, 86401, 86402], dtype="int64"),
            TARGET_COL: np.array([0, 1, 0], dtype="int64"),
            "TransactionAmt": np.array([10.5, 20.25, 30.75], dtype="float64"),
            "C1": np.array([1, 2, 3], dtype="int64"),
        }
    )
    out = downcast_numeric(df)
    assert pd.api.types.is_integer_dtype(out[ID_COL])
    assert pd.api.types.is_integer_dtype(out[TIME_COL])
    assert pd.api.types.is_integer_dtype(out[TARGET_COL])
    assert out["TransactionAmt"].dtype == np.float32
    assert pd.api.types.is_integer_dtype(out["C1"])


def test_chronological_split_strict_ordering_and_boundary_ties() -> None:
    df = make_fixture(n=2000, seed=0)
    tr, va, te = chronological_split(df, fractions=(0.6, 0.2, 0.2))

    # Strict < inequalities (no equal timestamps straddling boundaries).
    assert tr[TIME_COL].max() < va[TIME_COL].min()
    assert va[TIME_COL].max() < te[TIME_COL].min()
    assert len(tr) + len(va) + len(te) == len(df)

    # Boundary timestamps from the fixture cluster at positional cutoffs must go to later split.
    sorted_dt = df.sort_values([TIME_COL, ID_COL])[TIME_COL].reset_index(drop=True)
    b1_dt = int(sorted_dt.iloc[int(len(df) * 0.6)])
    b2_dt = int(sorted_dt.iloc[int(len(df) * 0.8)])
    assert (tr[TIME_COL] == b1_dt).sum() == 0
    assert (va[TIME_COL] == b1_dt).sum() == 5
    assert (va[TIME_COL] == b2_dt).sum() == 0
    assert (te[TIME_COL] == b2_dt).sum() == 5


def test_feature_count_exclusions_and_determinism() -> None:
    df = make_fixture(n=2000, seed=0)
    tr, va, te = chronological_split(df)

    prep1 = FraudPreprocessor().fit(tr)
    prep2 = FraudPreprocessor().fit(tr)

    # 30-50 features, deterministic across runs with fixed seed 42.
    assert MIN_FEATURES <= len(prep1.selected_features_) <= MAX_FEATURES
    assert prep1.selected_features_ == prep2.selected_features_

    # Protected columns never appear as features.
    for col in PROTECTED_COLS:
        assert col not in prep1.selected_features_

    # High-missingness (>80%) and constant fixture columns dropped.
    dropped_miss = set(prep1.selection_report_["dropped_high_missing"])
    dropped_const = set(prep1.selection_report_["dropped_constant"])
    assert {"D14", "D15", "V24", "V25"}.issubset(dropped_miss)
    assert "V23" in dropped_const


def test_corr_deduplication_skips_near_duplicate_v_column() -> None:
    df = make_fixture(n=2000, seed=0)
    tr, _, _ = chronological_split(df)
    prep = FraudPreprocessor(corr_threshold=CORR_THRESHOLD).fit(tr)

    # V1 and V2 are constructed with |corr| > 0.99; both cannot be selected.
    assert not ("V1" in prep.selected_features_ and "V2" in prep.selected_features_)
    skipped_names = {entry["column"] for entry in prep.selection_report_["corr_skipped"]}
    assert ("V1" in skipped_names) or ("V2" in skipped_names)


def test_identical_columns_and_verify_splits(tmp_path: Path) -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, va_raw, te_raw = chronological_split(df)
    prep, (tr, va, te), (tr_enc, va_enc, te_enc) = run_pipeline(
        tr_raw, va_raw, te_raw, output_dir=tmp_path
    )

    assert list(tr.columns) == list(va.columns) == list(te.columns)
    assert list(tr_enc.columns) == list(va_enc.columns) == list(te_enc.columns)
    assert list(tr.columns) == list(tr_enc.columns)

    assert verify_splits_check(tr, va, te) == []
    assert verify_splits_check(tr_enc, va_enc, te_enc) == []

    # No NaNs remain in either view.
    assert tr.isna().sum().sum() == 0
    assert va.isna().sum().sum() == 0
    assert te.isna().sum().sum() == 0
    assert tr_enc.isna().sum().sum() == 0
    assert va_enc.isna().sum().sum() == 0
    assert te_enc.isna().sum().sum() == 0

    # Round-trip check against saved parquet files.
    tr_disk = pd.read_parquet(tmp_path / "train.parquet")
    assert pd.api.types.is_integer_dtype(tr_disk[ID_COL])
    assert pd.api.types.is_integer_dtype(tr_disk[TIME_COL])
    assert list(tr_disk.columns) == list(tr.columns)


def test_frequency_encoding_and_categorical_sentinels() -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, va_raw, te_raw = chronological_split(df)

    # Inject explicit unseen IDs and unseen/missing categoricals in val.
    va_mod = va_raw.copy()
    va_mod.loc[va_mod.index[0], "card1"] = 123456789.0
    va_mod.loc[va_mod.index[1], "card1"] = np.nan
    va_mod.loc[va_mod.index[2], "card4"] = "totally_new_brand"
    va_mod.loc[va_mod.index[3], "card4"] = np.nan

    prep = FraudPreprocessor().fit(tr_raw)
    tr_read = prep.transform(tr_raw)
    va_read = prep.transform(va_mod)
    va_enc = prep.encode(va_read)

    for col in FREQ_ENCODE_COLS:
        assert col in prep.numeric_features_
        assert col not in prep.categorical_features_
        assert pd.api.types.is_float_dtype(tr_read[col])
        assert prep.schema_["columns"][col]["type"] == "numeric"
        assert prep.schema_["columns"][col]["integer"] is False
        # Missing must be its own counted level in train freq map.
        assert MISSING_SENTINEL in prep.freq_maps_[col]

    # Unseen card1 -> 0.0; missing card1 -> train missing-level frequency (> 0).
    assert va_read.loc[0, "card1"] == 0.0
    assert va_read.loc[1, "card1"] == pytest.approx(prep.freq_maps_["card1"][MISSING_SENTINEL], rel=1e-5)

    # Readable frame keeps non-ID categoricals as strings with sentinels.
    assert va_read.loc[2, "card4"] == UNKNOWN_SENTINEL
    assert va_read.loc[3, "card4"] == MISSING_SENTINEL
    assert pd.api.types.is_object_dtype(va_read["card4"]) or pd.api.types.is_string_dtype(va_read["card4"])

    # Encoded frame maps unseen category to dedicated code len(train_categories).
    assert pd.api.types.is_integer_dtype(va_enc["card4"])
    assert va_enc.loc[2, "card4"] == len(prep.categories_["card4"])


def test_no_leakage_from_val_or_test(tmp_path: Path) -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, va_raw, te_raw = chronological_split(df)

    # Mutate every non-protected column in val/test aggressively.
    va_corrupt = va_raw.copy()
    te_corrupt = te_raw.copy()
    for part in (va_corrupt, te_corrupt):
        for col in part.columns:
            if col in PROTECTED_COLS:
                continue
            if pd.api.types.is_numeric_dtype(part[col]):
                part[col] = part[col].fillna(0.0) * 1000.0 + 99999.0
            else:
                part[col] = "corrupted_unseen_value"

    dir_a = tmp_path / "clean"
    dir_b = tmp_path / "corrupt"
    prep_a, (tr_a, _, _), (tr_enc_a, _, _) = run_pipeline(tr_raw, va_raw, te_raw, output_dir=dir_a)
    prep_b, (tr_b, _, _), (tr_enc_b, _, _) = run_pipeline(tr_raw, va_corrupt, te_corrupt, output_dir=dir_b)

    assert prep_a.selected_features_ == prep_b.selected_features_
    assert prep_a.medians_ == prep_b.medians_
    assert prep_a.freq_maps_ == prep_b.freq_maps_
    assert prep_a.categories_ == prep_b.categories_
    assert prep_a.schema_ == prep_b.schema_
    pd.testing.assert_frame_equal(tr_a, tr_b)
    pd.testing.assert_frame_equal(tr_enc_a, tr_enc_b)


def test_schema_json_structure(tmp_path: Path) -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, va_raw, te_raw = chronological_split(df)
    run_pipeline(tr_raw, va_raw, te_raw, output_dir=tmp_path)

    schema_path = tmp_path / "schema.json"
    assert schema_path.exists()
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    assert "meta" in schema and "columns" in schema
    assert set(schema["columns"].keys()) == set(schema["meta"]["selected_features"])
    assert len(schema["columns"]) == schema["meta"]["n_features"]
    assert MIN_FEATURES <= schema["meta"]["n_features"] <= MAX_FEATURES

    required_keys = {"type", "min", "max", "integer", "categories"}
    for col, info in schema["columns"].items():
        assert required_keys.issubset(info.keys()), f"Missing keys for {col}"
        assert info["type"] in ("numeric", "categorical")
        if info["type"] == "numeric":
            assert info["min"] <= info["max"]
            assert isinstance(info["integer"], bool)
            assert info["categories"] is None
        else:
            assert isinstance(info["categories"], list) and len(info["categories"]) > 0
            assert info["min"] is None and info["max"] is None and info["integer"] is None
