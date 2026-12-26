"""Unit tests for Phase 1.4 Gower-style DCR privacy diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.privacy import (
    DCR_DISCLAIMER,
    dcr_report,
    dual_control_dcr_report,
    split_in_time_control,
)


def _make_synthetic_fraud_pool(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "TransactionAmt": rng.lognormal(4.0, 0.8, size=n).astype("float32"),
            "C1": rng.poisson(2.0, size=n).astype("float32"),
            "D1": rng.normal(10.0, 5.0, size=n).astype("float32"),
            "card4": rng.choice(["visa", "mastercard", "discover"], size=n),
            "ProductCD": rng.choice(["W", "C", "R"], size=n),
        }
    )
    return df, ["TransactionAmt", "C1", "D1"], ["card4", "ProductCD"]


def test_split_in_time_control_disjoint_and_deterministic() -> None:
    df, _, _ = _make_synthetic_fraud_pool(n=200, seed=1)
    m1, c1 = split_in_time_control(df, holdout_frac=0.15, seed=42)
    m2, c2 = split_in_time_control(df, holdout_frac=0.15, seed=42)

    assert len(c1) == 30
    assert len(m1) == 170
    assert len(m1) + len(c1) == len(df)
    pd.testing.assert_frame_equal(m1, m2)
    pd.testing.assert_frame_equal(c1, c2)

    # Zero row overlap between members and in-time control.
    merged_keys = pd.merge(m1, c1, on=list(df.columns), how="inner")
    assert len(merged_keys) == 0


def test_dcr_detects_exact_copy_memorization() -> None:
    df, num_cols, cat_cols = _make_synthetic_fraud_pool(n=400, seed=2)
    members, control = split_in_time_control(df, holdout_frac=0.5, seed=42)
    # Exact copies from members should match at distance 0 against equal-sized full reference.
    synth = members.iloc[:80].copy().reset_index(drop=True)

    rep = dcr_report(synth, members, control, num_cols, cat_cols, seed=42, repeats=3)
    assert rep["exact_match_rate"] == pytest.approx(1.0)
    assert rep["median_members"] == pytest.approx(0.0)
    assert rep["p5_members"] == pytest.approx(0.0)
    assert rep["share_closer_to_members"] > 0.90
    assert rep["memorization_flag"] is True
    assert rep["reference_size"] == len(control)

    # Also verify subsampled case (len(members) > len(control)): exact_match_rate stays 1.0.
    members_big, control_small = split_in_time_control(df, holdout_frac=0.25, seed=42)
    synth_big = members_big.iloc[:80].copy().reset_index(drop=True)
    rep_sub = dcr_report(synth_big, members_big, control_small, num_cols, cat_cols, seed=42, repeats=3)
    assert rep_sub["reference_size"] == len(control_small)
    assert rep_sub["exact_match_rate"] == pytest.approx(1.0)
    assert rep_sub["median_members"] < rep_sub["median_control"]
    assert rep_sub["memorization_flag"] is True


def test_dcr_unmemorized_equal_size_near_half() -> None:
    df, num_cols, cat_cols = _make_synthetic_fraud_pool(n=1200, seed=3)
    # Deliberately make members much larger than control to verify equal-size subsampling.
    members = df.iloc[:700].reset_index(drop=True)
    control = df.iloc[700:900].reset_index(drop=True)
    fresh_synth = df.iloc[900:1200].reset_index(drop=True)

    rep = dcr_report(fresh_synth, members, control, num_cols, cat_cols, seed=42, repeats=5)
    assert rep["reference_size"] == 200  # min(700, 200)
    assert 0.38 <= rep["share_closer_to_members"] <= 0.62
    assert rep["exact_match_rate"] == 0.0
    assert rep["memorization_flag"] is False


def test_dcr_reproducibility_and_dual_control_report() -> None:
    df, num_cols, cat_cols = _make_synthetic_fraud_pool(n=600, seed=4)
    members = df.iloc[:300].reset_index(drop=True)
    in_time = df.iloc[300:400].reset_index(drop=True)
    later = df.iloc[400:500].copy().reset_index(drop=True)
    later["TransactionAmt"] = later["TransactionAmt"] * 2.5  # simulate drift
    synth = df.iloc[500:600].reset_index(drop=True)

    r1 = dual_control_dcr_report(synth, members, in_time, later, num_cols, cat_cols, seed=42, repeats=3)
    r2 = dual_control_dcr_report(synth, members, in_time, later, num_cols, cat_cols, seed=42, repeats=3)

    assert r1 == r2
    assert "in_time_control" in r1 and "later_period_control" in r1
    assert r1["memorization_flag"] == r1["in_time_control"]["memorization_flag"]
    assert r1["disclaimer"] == DCR_DISCLAIMER
    # Due to drift in later control, members should look closer relative to later than in-time.
    assert r1["later_period_control"]["share_closer_to_members"] >= r1["in_time_control"]["share_closer_to_members"] - 0.1
