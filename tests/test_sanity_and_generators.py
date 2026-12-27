"""Unit and integration tests for Phase 1.3 domain sanity checks and CTGAN generator."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROTECTED_COLS, TARGET_COL
from src.data_pipeline.loader import chronological_split, make_fixture
from src.data_pipeline.preprocessor import FraudPreprocessor
from src.evaluation.sanity import invalid_mask, pass_rate, violation_counts
from src.models.generators.base import (
    BaseGenerator,
    sample_valid,
    slice_nested_ratios,
)
from src.models.generators.sdv_models import (
    CTGANGenerator,
    TVAEGenerator,
    extract_fraud_train_features,
    extract_legit_train_features,
    resolve_ctgan_batch_size,
    resolve_even_batch_size,
)
from src.models.generators.tabddpm import TabDDPMGenerator


def _mini_schema() -> dict[str, dict[str, Any]]:
    return {
        "TransactionAmt": {"type": "numeric", "min": 1.0, "max": 500.0, "integer": False, "categories": None},
        "D1": {"type": "numeric", "min": -5.0, "max": 100.0, "integer": False, "categories": None},
        "C1": {"type": "numeric", "min": 0.0, "max": 10.0, "integer": True, "categories": None},
        "card4": {"type": "categorical", "min": None, "max": None, "integer": None, "categories": ["visa", "mastercard"]},
    }


def test_sanity_rules_and_violation_counts() -> None:
    schema = _mini_schema()
    df = pd.DataFrame(
        {
            "TransactionAmt": [10.0, -2.0, 999.0, 20.0, np.nan, 15.0],
            "D1": [-3.0, 5.0, 5.0, 5.0, 5.0, 5.0],  # -3.0 allowed because train min is -5.0
            "C1": [1.0, 1.0, 1.0, 1.5, 1.0, 1.0],
            "card4": ["visa", "visa", "visa", "visa", "visa", "invalid_brand"],
        }
    )
    bad = invalid_mask(df, schema)
    assert bad.tolist() == [False, True, True, True, True, True]
    assert pass_rate(df, schema) == pytest.approx(1.0 / 6.0)

    counts = violation_counts(df, schema)
    assert counts["negative_transaction_amt"] == 1
    assert counts["out_of_range"] == 2  # -2.0 and 999.0
    assert counts["non_integer"] == 1  # 1.5
    assert counts["null"] == 1  # nan
    assert counts["invalid_category"] == 1  # invalid_brand


class _HalfInvalidFakeGenerator(BaseGenerator):
    """Returns alternating valid/invalid rows to verify sample_valid top-up & pre-filter rate."""

    def fit(self, df, schema, seed):
        return self

    def sample(self, n: int) -> pd.DataFrame:
        rows = []
        for i in range(n):
            amt = 25.0 if i % 2 == 0 else -10.0
            rows.append({"TransactionAmt": amt, "D1": 1.0, "C1": 2.0, "card4": "visa"})
        return pd.DataFrame(rows)

    def save(self, path):
        return Path(path)

    @classmethod
    def load(cls, path):
        return cls()


def test_sample_valid_tops_up_and_records_pre_filter_rate() -> None:
    schema = _mini_schema()
    gen = _HalfInvalidFakeGenerator()
    valid_df, stats = sample_valid(gen, n=10, schema=schema, max_rounds=5)

    assert len(valid_df) == 10
    assert pass_rate(valid_df, schema) == 1.0
    assert stats["initial_pass_rate"] == pytest.approx(0.5)
    assert stats["pre_filter_pass_rate"] == pytest.approx(0.5, abs=0.1)
    assert stats["rounds"] >= 2
    assert stats["raw_sampled"] > 10


def test_sample_valid_raises_when_retry_cap_exceeded() -> None:
    schema = _mini_schema()

    class _AlwaysInvalid(BaseGenerator):
        def fit(self, df, schema, seed): return self
        def sample(self, n):
            return pd.DataFrame({"TransactionAmt": [-1.0] * n, "D1": [0.0] * n, "C1": [0.0] * n, "card4": ["bad"] * n})
        def save(self, path): return Path(path)
        @classmethod
        def load(cls, path): return cls()

    with pytest.raises(RuntimeError, match="sample_valid"):
        sample_valid(_AlwaysInvalid(), n=5, schema=schema, max_rounds=2)


def test_slice_nested_ratios_are_nested() -> None:
    pool = pd.DataFrame({"x": np.arange(200)})
    slices = slice_nested_ratios(pool, n_train_fraud=100, ratios=(0.5, 1.0, 2.0))
    assert len(slices[0.5]) == 50
    assert len(slices[1.0]) == 100
    assert len(slices[2.0]) == 200
    pd.testing.assert_frame_equal(slices[0.5], slices[1.0].iloc[:50].reset_index(drop=True))
    pd.testing.assert_frame_equal(slices[1.0], slices[2.0].iloc[:100].reset_index(drop=True))


def test_resolve_ctgan_batch_size() -> None:
    assert resolve_ctgan_batch_size(11988, 250, pac=10) == 250
    assert resolve_ctgan_batch_size(43, 500, pac=10) == 40
    assert resolve_ctgan_batch_size(43, 250, pac=10) == 40
    with pytest.raises(ValueError, match="at least 10"):
        resolve_ctgan_batch_size(8, 250, pac=10)


def test_ctgan_generator_fit_sample_save_load_on_fixture(tmp_path: Path) -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, _, _ = chronological_split(df)
    prep = FraudPreprocessor().fit(tr_raw)
    tr_read = prep.transform(tr_raw)

    fraud_df = extract_fraud_train_features(tr_read)
    for col in PROTECTED_COLS:
        assert col not in fraud_df.columns
    assert (tr_read[TARGET_COL] == 1).sum() == len(fraud_df)

    # Guard: refusing protected columns in fit().
    with pytest.raises(ValueError, match="protected columns"):
        CTGANGenerator(epochs=1, enable_gpu=False).fit(tr_read.head(50), prep.schema_, seed=42)

    gen = CTGANGenerator(
        epochs=2,
        batch_size=250,
        pac=10,
        generator_dim=(64, 64),
        discriminator_dim=(64, 64),
        enable_gpu=False,
        log_transform_cols=("TransactionAmt",),
    )
    gen.fit(fraud_df, prep.schema_, seed=42)
    assert gen.effective_batch_size_ == (len(fraud_df) // 10) * 10
    assert "TransactionAmt" in gen.active_log_cols_

    synth = gen.sample(20)
    assert len(synth) == 20
    assert list(synth.columns) == list(fraud_df.columns)
    for col in fraud_df.columns:
        assert synth[col].dtype == fraud_df[col].dtype
    assert (synth["TransactionAmt"] >= 0).all()

    # Save & load round-trip.
    save_dir = tmp_path / "ctgan_ckpt"
    gen.save(save_dir)
    loaded = CTGANGenerator.load(save_dir)
    synth2 = loaded.sample(15)
    assert len(synth2) == 15
    assert list(synth2.columns) == list(fraud_df.columns)
    assert 0.0 <= pass_rate(synth2, prep.schema_) <= 1.0


def test_tvae_generator_fit_sample_save_load_on_fixture(tmp_path: Path) -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, _, _ = chronological_split(df)
    prep = FraudPreprocessor().fit(tr_raw)
    tr_read = prep.transform(tr_raw)

    fraud_df = extract_fraud_train_features(tr_read)
    assert resolve_even_batch_size(len(fraud_df), 500) % 2 == 0

    with pytest.raises(ValueError, match="protected columns"):
        TVAEGenerator(epochs=1, enable_gpu=False).fit(tr_read.head(50), prep.schema_, seed=42)

    gen = TVAEGenerator(
        epochs=2,
        batch_size=500,
        compress_dims=(64, 64),
        decompress_dims=(64, 64),
        enable_gpu=False,
    )
    gen.fit(fraud_df, prep.schema_, seed=42)
    synth = gen.sample(20)
    assert len(synth) == 20
    assert list(synth.columns) == list(fraud_df.columns)
    for col in fraud_df.columns:
        assert synth[col].dtype == fraud_df[col].dtype
    assert (synth["TransactionAmt"] >= 0).all()

    save_dir = tmp_path / "tvae_ckpt"
    gen.save(save_dir)
    loaded = TVAEGenerator.load(save_dir)
    synth2 = loaded.sample(15)
    assert len(synth2) == 15
    assert list(synth2.columns) == list(fraud_df.columns)
    assert 0.0 <= pass_rate(synth2, prep.schema_) <= 1.0


def test_tabddpm_generator_fit_sample_save_load_on_fixture(tmp_path: Path) -> None:
    df = make_fixture(n=2000, seed=0)
    tr_raw, _, _ = chronological_split(df)
    prep = FraudPreprocessor().fit(tr_raw)
    tr_read = prep.transform(tr_raw)

    fraud_df = extract_fraud_train_features(tr_read)
    legit_sub = extract_legit_train_features(tr_read, subsample=200, seed=42)
    assert len(legit_sub) == 200
    for col in PROTECTED_COLS:
        assert col not in legit_sub.columns

    with pytest.raises(ValueError, match="protected columns"):
        TabDDPMGenerator(num_timesteps=10, epochs=1, enable_gpu=False).fit(
            tr_read.head(50), prep.schema_, seed=42
        )

    gen = TabDDPMGenerator(
        num_timesteps=20,
        epochs=3,
        batch_size=32,
        hidden_dims=(64, 64),
        time_dim=32,
        enable_gpu=False,
        sample_batch_size=16,
    )
    gen.fit(fraud_df, prep.schema_, seed=42)
    assert gen.last_loss_ is not None and np.isfinite(gen.last_loss_)
    synth = gen.sample(25)
    assert len(synth) == 25
    assert list(synth.columns) == list(fraud_df.columns)
    for col in fraud_df.columns:
        assert synth[col].dtype == fraud_df[col].dtype
    assert pass_rate(synth, prep.schema_) == 1.0

    save_dir = tmp_path / "tabddpm_ckpt"
    gen.save(save_dir)
    loaded = TabDDPMGenerator.load(save_dir)
    synth2 = loaded.sample(15)
    assert len(synth2) == 15
    assert list(synth2.columns) == list(fraud_df.columns)
    assert pass_rate(synth2, prep.schema_) == 1.0
