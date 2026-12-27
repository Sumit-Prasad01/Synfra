"""Phase 2.3 utility suite: augmentation lift and TSTR (Train on Synthetic, Test on Real)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import N_TRIALS, TARGET_COL
from src.models.classifiers import TuningResult, tune_and_evaluate_xgb


def augmentation_lift(method_pr_auc: float, none_pr_auc: float) -> float:
    """Paired PR-AUC lift relative to the no-resampling baseline for the same seed."""
    return float(method_pr_auc - none_pr_auc)


def encode_readable_features(
    df: pd.DataFrame,
    cols_schema: dict[str, dict[str, Any]],
    feature_cols: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Encode a readable feature frame into classifier-ready ordinal codes matching schema.json."""
    out = df[feature_cols].copy().reset_index(drop=True)
    for col in categorical_features:
        cats = cols_schema[col]["categories"]
        mapping = {str(cat): idx for idx, cat in enumerate(cats)}
        unknown_code = len(cats)
        out[col] = out[col].astype(str).map(mapping).fillna(unknown_code).astype("int32")
    for col in feature_cols:
        if col not in categorical_features and out[col].dtype != np.float32:
            out[col] = out[col].astype("float32")
    return out


def assemble_tstr_train(
    synth_legit_readable: pd.DataFrame,
    synth_fraud_readable: pd.DataFrame,
    schema: dict[str, Any],
    feature_cols: list[str],
    categorical_features: list[str],
    target_fraud_rate: float,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Assemble a fully synthetic, classifier-ready training set matching the real train class ratio."""
    if not (0.0 < target_fraud_rate < 1.0):
        raise ValueError(f"target_fraud_rate must be in (0, 1), got {target_fraud_rate}.")
    cols_schema = schema["columns"] if ("columns" in schema and "meta" in schema) else schema

    n_legit = len(synth_legit_readable)
    n_fraud_target = max(1, int(round(n_legit * target_fraud_rate / (1.0 - target_fraud_rate))))
    if len(synth_fraud_readable) < n_fraud_target:
        raise ValueError(
            f"Need {n_fraud_target} synthetic fraud rows for target_fraud_rate={target_fraud_rate:.4f} "
            f"with {n_legit} legit rows, got {len(synth_fraud_readable)}."
        )

    fraud_slice = synth_fraud_readable.iloc[:n_fraud_target].reset_index(drop=True)
    legit_enc = encode_readable_features(synth_legit_readable, cols_schema, feature_cols, categorical_features)
    fraud_enc = encode_readable_features(fraud_slice, cols_schema, feature_cols, categorical_features)

    X_syn = pd.concat([legit_enc, fraud_enc], ignore_index=True)
    y_syn = np.concatenate(
        [np.zeros(len(legit_enc), dtype="int8"), np.ones(len(fraud_enc), dtype="int8")]
    )

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(X_syn))
    return X_syn.iloc[perm].reset_index(drop=True), y_syn[perm]


def evaluate_tstr(
    X_synth_train: pd.DataFrame,
    y_synth_train: np.ndarray | pd.Series,
    X_real_val: pd.DataFrame,
    y_real_val: np.ndarray | pd.Series,
    X_real_test: pd.DataFrame,
    y_real_test: np.ndarray | pd.Series,
    seed: int,
    n_trials: int = N_TRIALS,
    categorical_features: list[str] | None = None,
    schema: dict[str, Any] | None = None,
    use_gpu: bool | None = None,
    trtr_pr_auc: float | None = None,
) -> tuple[TuningResult, dict[str, Any]]:
    """Train & tune on fully synthetic data, early-stop/tune on **real val**, score on **real test**.

    Explicitly records that validation and early stopping use real ``val``.
    """
    res = tune_and_evaluate_xgb(
        X_train=X_synth_train,
        y_train=y_synth_train,
        X_val=X_real_val,
        y_val=y_real_val,
        X_test=X_real_test,
        y_test=y_real_test,
        seed=int(seed),
        n_trials=int(n_trials),
        scale_pos_weight=1.0,
        categorical_features=categorical_features,
        schema=schema,
        use_gpu=use_gpu,
    )
    summary: dict[str, Any] = {
        "protocol": "TSTR (synthetic train, real val tuning/thresholds, real untouched test)",
        "val_is_real": True,
        "n_synth_rows": int(len(X_synth_train)),
        "synth_fraud_rate": float(np.mean(y_synth_train)),
        **res.metrics,
        "trtr_pr_auc": None if trtr_pr_auc is None else float(trtr_pr_auc),
        "tstr_minus_trtr_pr_auc": (
            None if trtr_pr_auc is None else float(res.metrics["pr_auc"] - trtr_pr_auc)
        ),
        "tstr_to_trtr_ratio": (
            None if (trtr_pr_auc is None or trtr_pr_auc == 0) else float(res.metrics["pr_auc"] / trtr_pr_auc)
        ),
    }
    return res, summary
