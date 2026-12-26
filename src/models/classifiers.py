"""Equal-budget Optuna tuning wrapper for XGBoost (GPU hist) with val-only early stopping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.config import N_TRIALS, PROTECTED_COLS
from src.evaluation.metrics import evaluate

optuna.logging.set_verbosity(optuna.logging.WARNING)

EARLY_STOPPING_ROUNDS: int = 50
MAX_BOOST_ROUNDS: int = 2000


@dataclass
class TuningResult:
    """Result container for a single tuned XGBoost classifier run."""

    model: xgb.Booster
    best_params: dict[str, Any]
    best_val_ap: float
    best_iteration: int
    n_trials_completed: int
    scale_pos_weight: float
    val_scores: np.ndarray
    test_scores: np.ndarray
    metrics: dict[str, float | None]


def get_feature_columns(df: pd.DataFrame, protected_cols: tuple[str, ...] = PROTECTED_COLS) -> list[str]:
    """Return ordered model feature columns excluding protected ID/time/target columns."""
    protected = set(protected_cols)
    return [c for c in df.columns if c not in protected]


def prepare_xgb_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    categorical_features: list[str] | None = None,
    schema: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Prepare an XGBoost input frame with categorical columns typed consistently as category."""
    x = df[feature_cols].copy()
    cat_cols = [c for c in (categorical_features or []) if c in x.columns]
    for col in cat_cols:
        # Include schema train categories + unknown integer code so train/val/test share categories.
        if schema and col in schema.get("columns", {}) and schema["columns"][col]["type"] == "categorical":
            n_cats = len(schema["columns"][col]["categories"])
            if pd.api.types.is_integer_dtype(x[col]):
                cats = list(range(n_cats + 1))
                x[col] = pd.Categorical(x[col], categories=cats)
            else:
                x[col] = x[col].astype("category")
        else:
            x[col] = x[col].astype("category")
    return x


def _sample_xgb_params(
    trial: optuna.Trial,
    seed: int,
    scale_pos_weight: float,
    device: str,
) -> dict[str, Any]:
    """Identical hyperparameter search space used for every baseline and generator."""
    return {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": device,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "scale_pos_weight": float(scale_pos_weight),
        "seed": int(seed),
        "verbosity": 0,
    }


def _resolve_xgb_device(use_gpu: bool | None) -> str:
    if use_gpu is False:
        return "cpu"
    if use_gpu is True:
        return "cuda"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def tune_and_evaluate_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    X_val: pd.DataFrame,
    y_val: np.ndarray | pd.Series,
    X_test: pd.DataFrame,
    y_test: np.ndarray | pd.Series,
    seed: int,
    n_trials: int = N_TRIALS,
    scale_pos_weight: float = 1.0,
    categorical_features: list[str] | None = None,
    schema: dict[str, Any] | None = None,
    targets: tuple[float, ...] = (0.5, 0.8),
    use_gpu: bool | None = None,
) -> TuningResult:
    """Tune XGBoost on real val average precision with equal trial budget and evaluate on test.

    Reuses ``xgb.DMatrix`` objects across Optuna trials to avoid repeated CPU->GPU copies and
    device-mismatch prediction warnings. Early stopping and Optuna objective use **real val only**.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}.")

    feature_cols = list(X_train.columns)
    if list(X_val.columns) != feature_cols or list(X_test.columns) != feature_cols:
        raise ValueError("Feature columns must match identically across train, val, and test.")

    y_tr = np.asarray(y_train, dtype="int8")
    y_va = np.asarray(y_val, dtype="int8")
    y_te = np.asarray(y_test, dtype="int8")

    device = _resolve_xgb_device(use_gpu)
    X_tr_xgb = prepare_xgb_frame(X_train, feature_cols, categorical_features, schema)
    X_va_xgb = prepare_xgb_frame(X_val, feature_cols, categorical_features, schema)
    X_te_xgb = prepare_xgb_frame(X_test, feature_cols, categorical_features, schema)

    dtrain = xgb.DMatrix(X_tr_xgb, label=y_tr, enable_categorical=True)
    dval = xgb.DMatrix(X_va_xgb, label=y_va, enable_categorical=True)
    dtest = xgb.DMatrix(X_te_xgb, label=y_te, enable_categorical=True)

    best_state: dict[str, Any] = {
        "ap": -1.0,
        "model": None,
        "params": None,
        "best_iteration": 0,
        "val_scores": None,
    }

    def objective(trial: optuna.Trial) -> float:
        params = _sample_xgb_params(
            trial, seed=seed, scale_pos_weight=scale_pos_weight, device=device
        )
        booster = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=MAX_BOOST_ROUNDS,
            evals=[(dval, "val")],
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose_eval=False,
        )
        best_iter = int(booster.best_iteration)
        val_scores = booster.predict(dval, iteration_range=(0, best_iter + 1))
        ap = float(average_precision_score(y_va, val_scores))
        if ap > best_state["ap"]:
            best_state["ap"] = ap
            best_state["model"] = booster
            best_state["params"] = {k: v for k, v in params.items()}
            best_state["best_iteration"] = best_iter
            best_state["val_scores"] = val_scores
        return ap

    sampler = optuna.samplers.TPESampler(seed=int(seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=int(n_trials))

    best_model: xgb.Booster = best_state["model"]
    best_iter = int(best_state["best_iteration"])
    val_scores: np.ndarray = best_state["val_scores"]
    test_scores: np.ndarray = best_model.predict(dtest, iteration_range=(0, best_iter + 1))
    metrics = evaluate(y_va, val_scores, y_te, test_scores, targets=targets)
    metrics["val_pr_auc"] = float(best_state["ap"])

    return TuningResult(
        model=best_model,
        best_params=best_state["params"],
        best_val_ap=float(best_state["ap"]),
        best_iteration=best_iter,
        n_trials_completed=len(study.trials),
        scale_pos_weight=float(scale_pos_weight),
        val_scores=val_scores,
        test_scores=test_scores,
        metrics=metrics,
    )
