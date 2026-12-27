"""Unit tests for Phase 2.2 (fidelity), Phase 2.3 (TSTR/utility), and Phase 2.4 (MIA)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TARGET_COL
from src.data_pipeline.loader import chronological_split, make_fixture
from src.data_pipeline.preprocessor import FraudPreprocessor
from src.evaluation.fidelity import (
    categorical_fidelity,
    correlation_fidelity,
    fidelity_report,
    numeric_fidelity,
    real_vs_synthetic_auc,
)
from src.evaluation.privacy import (
    MIA_INTERPRETATION_NOTE,
    MIA_THREAT_MODEL,
    dual_control_mia_report,
    mia_distance_attack,
)
from src.evaluation.utility import assemble_tstr_train, augmentation_lift, evaluate_tstr
from src.models.classifiers import get_feature_columns
from src.models.generators.sdv_models import (
    extract_fraud_train_features,
    extract_legit_train_features,
)


def _synth_pool(n: int = 300, seed: int = 0, shift: float = 0.0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0 + shift, 1.0, size=n).astype("float32")
    x2 = (0.7 * x1 + rng.normal(0.0, 0.5, size=n)).astype("float32")
    cat = rng.choice(["a", "b", "c"], size=n, p=[0.5, 0.3, 0.2])
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat})


def test_fidelity_metrics_identical_vs_shifted() -> None:
    ref = _synth_pool(n=300, seed=1)
    same = _synth_pool(n=300, seed=2)
    shifted = _synth_pool(n=300, seed=3, shift=4.0)

    n_same = numeric_fidelity(ref, same, ["x1", "x2"])
    n_shift = numeric_fidelity(ref, shifted, ["x1", "x2"])
    assert n_same["mean_ks"] < n_shift["mean_ks"]
    assert n_same["mean_wasserstein_norm"] < n_shift["mean_wasserstein_norm"]

    c_same = categorical_fidelity(ref, same, ["cat"])
    assert 0.0 <= c_same["mean_tvd"] <= 0.15

    corr_same = correlation_fidelity(ref, same, ["x1", "x2"])
    assert corr_same["corr_mae"] < 0.15

    c2st_same = real_vs_synthetic_auc(ref, same, ["x1", "x2"], ["cat"], seed=42, n_splits=5)
    c2st_shift = real_vs_synthetic_auc(ref, shifted, ["x1", "x2"], ["cat"], seed=42, n_splits=5)
    assert 0.35 <= c2st_same["c2st_roc_auc_mean"] <= 0.65
    assert c2st_shift["c2st_roc_auc_mean"] > 0.95


def test_fidelity_report_includes_drift_floor() -> None:
    tr = _synth_pool(n=250, seed=10, shift=0.0)
    later = _synth_pool(n=250, seed=11, shift=0.5)
    syn = _synth_pool(n=250, seed=12, shift=1.0)
    rep = fidelity_report(tr, later, syn, ["x1", "x2"], ["cat"], seed=42, n_splits=5)

    assert "synth_vs_later" in rep
    assert "drift_floor_train_vs_later" in rep
    assert "delta_vs_drift_floor" in rep
    assert rep["delta_vs_drift_floor"]["mean_ks"] == pytest.approx(
        rep["synth_vs_later"]["mean_ks"] - rep["drift_floor_train_vs_later"]["mean_ks"]
    )


def test_tstr_assembly_and_evaluation() -> None:
    assert augmentation_lift(0.51, 0.49) == pytest.approx(0.02)

    df = make_fixture(n=2000, seed=0)
    tr_raw, va_raw, te_raw = chronological_split(df)
    prep = FraudPreprocessor().fit(tr_raw)
    tr_read = prep.transform(tr_raw)
    va_enc = prep.encode(prep.transform(va_raw))
    te_enc = prep.encode(prep.transform(te_raw))
    feat_cols = get_feature_columns(va_enc)
    cat_cols = prep.categorical_features_

    legit_syn = extract_legit_train_features(tr_read, subsample=400, seed=42)
    fraud_syn = extract_fraud_train_features(tr_read)
    X_syn, y_syn = assemble_tstr_train(
        legit_syn,
        fraud_syn,
        schema=prep.schema_,
        feature_cols=feat_cols,
        categorical_features=cat_cols,
        target_fraud_rate=0.05,
        seed=42,
    )
    assert list(X_syn.columns) == feat_cols
    assert len(X_syn) == len(y_syn)
    assert abs(y_syn.mean() - 0.05) < 0.01

    res, summary = evaluate_tstr(
        X_syn,
        y_syn,
        va_enc[feat_cols],
        va_enc[TARGET_COL],
        te_enc[feat_cols],
        te_enc[TARGET_COL],
        seed=42,
        n_trials=2,
        categorical_features=cat_cols,
        schema=prep.schema_,
        use_gpu=False,
        trtr_pr_auc=0.45,
    )
    assert summary["val_is_real"] is True
    assert "real val" in summary["protocol"]
    assert np.isfinite(summary["pr_auc"])
    assert summary["tstr_minus_trtr_pr_auc"] == pytest.approx(summary["pr_auc"] - 0.45)
    assert res.n_trials_completed == 2


def test_mia_distance_attack_and_dual_control() -> None:
    members = _synth_pool(n=200, seed=20, shift=0.0)
    in_time = _synth_pool(n=200, seed=21, shift=0.0)
    later = _synth_pool(n=200, seed=22, shift=2.0)

    # Memorized synth (exact copies of members) -> AUC near 1.0.
    mem_rep = mia_distance_attack(members.copy(), members, in_time, ["x1", "x2"], ["cat"], seed=42)
    assert mem_rep["mia_roc_auc_mean"] > 0.99
    assert mem_rep["threat_model"] == MIA_THREAT_MODEL
    assert mem_rep["interpretation"] == MIA_INTERPRETATION_NOTE

    # Unmemorized independent synth -> AUC near 0.50 on in-time control.
    fresh = _synth_pool(n=250, seed=23, shift=0.0)
    dual = dual_control_mia_report(fresh, members, in_time, later, ["x1", "x2"], ["cat"], seed=42)
    assert 0.35 <= dual["in_time_control_primary"]["mia_roc_auc_mean"] <= 0.65
    assert dual["later_period_control_secondary"]["mia_roc_auc_mean"] > dual["in_time_control_primary"]["mia_roc_auc_mean"]
    assert dual["threat_model"] == MIA_THREAT_MODEL
