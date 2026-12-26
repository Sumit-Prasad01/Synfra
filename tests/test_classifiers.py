"""Unit and integration tests for Phase 1.2 metrics, classical baselines, and Optuna tuning."""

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
from src.evaluation.metrics import evaluate, f1_threshold, precision_threshold
from src.models.classical import (
    compute_class_weight,
    prepare_classical_train,
    prepare_smotenc,
)
from src.models.classifiers import get_feature_columns, tune_and_evaluate_xgb


def _make_encoded_fixture_splits(n: int = 2000, seed: int = 0):
    df = make_fixture(n=n, seed=seed)
    tr_raw, va_raw, te_raw = chronological_split(df)
    prep = FraudPreprocessor().fit(tr_raw)
    tr = prep.encode(prep.transform(tr_raw))
    va = prep.encode(prep.transform(va_raw))
    te = prep.encode(prep.transform(te_raw))
    return prep, tr, va, te


def test_metrics_val_only_thresholds_and_unreachable_precision() -> None:
    y_val = np.array([0, 0, 0, 0, 1, 1])
    s_val = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.9])
    y_test = np.array([0, 0, 0, 1, 1])
    s_test = np.array([0.15, 0.25, 0.75, 0.85, 0.95])

    t_f1 = f1_threshold(y_val, s_val)
    assert 0.4 < t_f1 <= 0.7

    t_p80 = precision_threshold(y_val, s_val, 0.8)
    assert t_p80 is not None and t_p80 >= 0.7

    out = evaluate(y_val, s_val, y_test, s_test, targets=(0.5, 0.8))
    assert 0.0 <= out["pr_auc"] <= 1.0
    assert 0.0 <= out["f1"] <= 1.0
    # At val threshold 0.7 on test: scores [0.75, 0.85, 0.95] -> tp=2, pred=3 -> recall=1.0, test_prec=2/3
    assert out["recall_at_p80"] == pytest.approx(1.0)
    assert out["test_precision_p80"] == pytest.approx(2.0 / 3.0)

    # Unreachable precision on val must return None (NA), never 0.
    y_bad = np.array([0, 0, 0, 0, 1])
    s_bad = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    assert precision_threshold(y_bad, s_bad, 0.9) is None
    out_na = evaluate(y_bad, s_bad, y_test, s_test, targets=(0.9,))
    assert out_na["recall_at_p90"] is None
    assert out_na["test_precision_p90"] is None


def test_classical_baselines_weights_and_smotenc() -> None:
    prep, tr, va, te = _make_encoded_fixture_splits(n=2000, seed=0)
    feature_cols = get_feature_columns(tr)
    X_tr = tr[feature_cols]
    y_tr = tr[TARGET_COL].to_numpy()
    cat_cols = prep.categorical_features_

    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())

    X_none, y_none, spw_none = prepare_classical_train("none", X_tr, y_tr, seed=42)
    assert len(X_none) == len(X_tr)
    assert spw_none == 1.0

    X_cw, y_cw, spw_cw = prepare_classical_train("class_weights", X_tr, y_tr, seed=42)
    assert len(X_cw) == len(X_tr)
    assert spw_cw == pytest.approx(compute_class_weight(y_tr))
    assert spw_cw == pytest.approx(n_neg / n_pos)

    for ratio in (0.5, 1.0, 2.0):
        X_sm, y_sm, spw_sm = prepare_smotenc(
            X_tr, y_tr, ratio=ratio, seed=42, categorical_features=cat_cols
        )
        expected_new = int(round(ratio * n_pos))
        assert spw_sm == 1.0
        assert int((y_sm == 0).sum()) == n_neg
        assert int((y_sm == 1).sum()) == n_pos + expected_new
        assert list(X_sm.columns) == feature_cols
        # SMOTENC must never invent fractional or unseen category codes.
        for col in cat_cols:
            valid_codes = set(X_tr[col].unique().tolist())
            assert set(X_sm[col].unique().tolist()).issubset(valid_codes)
            assert pd.api.types.is_integer_dtype(X_sm[col])


def test_tune_and_evaluate_xgb_budget_and_reproducibility() -> None:
    prep, tr, va, te = _make_encoded_fixture_splits(n=2000, seed=0)
    feature_cols = get_feature_columns(tr)

    res1 = tune_and_evaluate_xgb(
        tr[feature_cols],
        tr[TARGET_COL],
        va[feature_cols],
        va[TARGET_COL],
        te[feature_cols],
        te[TARGET_COL],
        seed=42,
        n_trials=2,
        scale_pos_weight=1.0,
        categorical_features=prep.categorical_features_,
        schema=prep.schema_,
        use_gpu=False,
    )
    res2 = tune_and_evaluate_xgb(
        tr[feature_cols],
        tr[TARGET_COL],
        va[feature_cols],
        va[TARGET_COL],
        te[feature_cols],
        te[TARGET_COL],
        seed=42,
        n_trials=2,
        scale_pos_weight=1.0,
        categorical_features=prep.categorical_features_,
        schema=prep.schema_,
        use_gpu=False,
    )

    assert res1.n_trials_completed == 2
    assert res1.scale_pos_weight == 1.0
    assert res1.best_params["scale_pos_weight"] == 1.0
    assert res1.best_params == res2.best_params
    assert np.isfinite(res1.metrics["pr_auc"])
    assert 0.0 <= res1.metrics["pr_auc"] <= 1.0
    assert 0.0 <= res1.metrics["f1"] <= 1.0
    assert len(res1.val_scores) == len(va)
    assert len(res1.test_scores) == len(te)


def test_tune_and_evaluate_xgb_fixes_class_weight_param() -> None:
    prep, tr, va, te = _make_encoded_fixture_splits(n=2000, seed=0)
    feature_cols = get_feature_columns(tr)
    spw = compute_class_weight(tr[TARGET_COL])

    res = tune_and_evaluate_xgb(
        tr[feature_cols],
        tr[TARGET_COL],
        va[feature_cols],
        va[TARGET_COL],
        te[feature_cols],
        te[TARGET_COL],
        seed=42,
        n_trials=2,
        scale_pos_weight=spw,
        categorical_features=prep.categorical_features_,
        schema=prep.schema_,
        use_gpu=False,
    )
    assert res.scale_pos_weight == pytest.approx(spw)
    assert res.best_params["scale_pos_weight"] == pytest.approx(spw)
