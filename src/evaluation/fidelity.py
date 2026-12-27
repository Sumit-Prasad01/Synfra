"""Phase 2.2 statistical fidelity suite: KS, normalized Wasserstein, TVD, corr delta, and C2ST AUC.

Always reports a **drift floor** (real train fraud vs. real held-out later fraud) so synthetic
data is judged against real temporal drift rather than against an idealized 0.0 / 0.50 baseline.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import PROTECTED_COLS


def _drop_protected(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [c for c in PROTECTED_COLS if c in df.columns]
    return df.drop(columns=drop_cols) if drop_cols else df


def numeric_fidelity(
    real_ref: pd.DataFrame,
    candidate: pd.DataFrame,
    numeric_cols: list[str],
    scale_ref: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute two-sample KS statistic and std-normalized 1D Wasserstein distance per column."""
    scaler_df = real_ref if scale_ref is None else scale_ref
    per_col: dict[str, dict[str, float]] = {}
    ks_vals: list[float] = []
    w_vals: list[float] = []

    for col in numeric_cols:
        r = pd.to_numeric(real_ref[col], errors="coerce").dropna().to_numpy(dtype="float64")
        c = pd.to_numeric(candidate[col], errors="coerce").dropna().to_numpy(dtype="float64")
        if r.size == 0 or c.size == 0:
            continue
        ks_stat = float(ks_2samp(r, c).statistic)
        std = float(pd.to_numeric(scaler_df[col], errors="coerce").dropna().std(ddof=0))
        scale = std if (np.isfinite(std) and std > 1e-12) else 1.0
        w_norm = float(wasserstein_distance(r, c) / scale)
        per_col[col] = {"ks": ks_stat, "wasserstein_norm": w_norm}
        ks_vals.append(ks_stat)
        w_vals.append(w_norm)

    return {
        "mean_ks": float(np.mean(ks_vals)) if ks_vals else float("nan"),
        "max_ks": float(np.max(ks_vals)) if ks_vals else float("nan"),
        "mean_wasserstein_norm": float(np.mean(w_vals)) if w_vals else float("nan"),
        "max_wasserstein_norm": float(np.max(w_vals)) if w_vals else float("nan"),
        "per_column": per_col,
    }


def categorical_fidelity(
    real_ref: pd.DataFrame,
    candidate: pd.DataFrame,
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Compute Total Variation Distance: 0.5 * sum |p_real - p_synth| over union of categories."""
    per_col: dict[str, float] = {}
    tvds: list[float] = []

    for col in categorical_cols:
        pr = real_ref[col].astype(str).value_counts(normalize=True)
        pc = candidate[col].astype(str).value_counts(normalize=True)
        cats = pr.index.union(pc.index)
        tvd = float(0.5 * np.abs(pr.reindex(cats, fill_value=0.0) - pc.reindex(cats, fill_value=0.0)).sum())
        per_col[col] = tvd
        tvds.append(tvd)

    return {
        "mean_tvd": float(np.mean(tvds)) if tvds else float("nan"),
        "max_tvd": float(np.max(tvds)) if tvds else float("nan"),
        "per_column": per_col,
    }


def correlation_fidelity(
    real_ref: pd.DataFrame,
    candidate: pd.DataFrame,
    numeric_cols: list[str],
) -> dict[str, float]:
    """Compare Pearson correlation matrices over numeric columns (upper triangle)."""
    if len(numeric_cols) < 2:
        return {"corr_mae": float("nan"), "corr_max_diff": float("nan"), "corr_frobenius": float("nan")}

    r_corr = real_ref[numeric_cols].astype("float64").corr().fillna(0.0).to_numpy()
    c_corr = candidate[numeric_cols].astype("float64").corr().fillna(0.0).to_numpy()
    diff = np.abs(r_corr - c_corr)
    iu = np.triu_indices(len(numeric_cols), k=1)
    upper = diff[iu]
    return {
        "corr_mae": float(np.mean(upper)),
        "corr_max_diff": float(np.max(upper)),
        "corr_frobenius": float(np.linalg.norm(r_corr - c_corr, ord="fro")),
    }


def real_vs_synthetic_auc(
    real_ref: pd.DataFrame,
    candidate: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int = 42,
    n_splits: int = 5,
    max_per_class: int | None = 10_000,
) -> dict[str, Any]:
    """Stratified 5-fold XGBoost classifier distinguishing real vs. synthetic/held-out rows.

    ROC-AUC near 0.50 means the classifier struggles to tell them apart.
    Excludes TransactionID, TransactionDT, and isFraud.
    """
    r_df = _drop_protected(real_ref)
    c_df = _drop_protected(candidate)
    feat_cols = list(numeric_cols) + list(categorical_cols)

    n = min(len(r_df), len(c_df))
    if max_per_class is not None:
        n = min(n, int(max_per_class))
    if n < n_splits * 2:
        raise ValueError(f"Need at least {n_splits * 2} rows per class for {n_splits}-fold C2ST, got {n}.")

    rng = np.random.default_rng(int(seed))
    r_idx = rng.choice(len(r_df), size=n, replace=False) if len(r_df) > n else np.arange(len(r_df))
    c_idx = rng.choice(len(c_df), size=n, replace=False) if len(c_df) > n else np.arange(len(c_df))

    X = pd.concat(
        [r_df.iloc[r_idx][feat_cols], c_df.iloc[c_idx][feat_cols]],
        ignore_index=True,
    )
    for col in categorical_cols:
        X[col] = X[col].astype(str).astype("category")
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float32")

    y = np.concatenate([np.zeros(n, dtype="int8"), np.ones(n, dtype="int8")])

    skf = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=int(seed))
    fold_aucs: list[float] = []
    for tr_idx, va_idx in skf.split(X, y):
        dtr = xgb.DMatrix(X.iloc[tr_idx], label=y[tr_idx], enable_categorical=True)
        dva = xgb.DMatrix(X.iloc[va_idx], label=y[va_idx], enable_categorical=True)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "device": "cpu",
            "max_depth": 5,
            "learning_rate": 0.08,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": int(seed),
            "verbosity": 0,
        }
        bst = xgb.train(params=params, dtrain=dtr, num_boost_round=150, verbose_eval=False)
        preds = bst.predict(dva)
        fold_aucs.append(float(roc_auc_score(y[va_idx], preds)))

    return {
        "c2st_roc_auc_mean": float(np.mean(fold_aucs)),
        "c2st_roc_auc_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) >= 2 else 0.0,
        "fold_aucs": fold_aucs,
        "n_per_class": int(n),
        "n_splits": int(n_splits),
    }


def fidelity_report(
    real_train_fraud: pd.DataFrame,
    real_later_fraud: pd.DataFrame,
    synth_fraud: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int = 42,
    n_splits: int = 5,
    max_per_class: int | None = 10_000,
) -> dict[str, Any]:
    """Compute full fidelity suite for ``synth_fraud`` vs. ``real_later_fraud`` plus drift floor.

    The **drift floor** compares ``real_train_fraud`` vs. ``real_later_fraud`` using the exact
    same metrics, anchoring interpretation to real temporal drift.
    """
    num_cols = list(numeric_cols)
    cat_cols = list(categorical_cols)

    def _pair_metrics(ref: pd.DataFrame, cand: pd.DataFrame) -> dict[str, Any]:
        num_m = numeric_fidelity(ref, cand, num_cols, scale_ref=real_train_fraud)
        cat_m = categorical_fidelity(ref, cand, cat_cols)
        corr_m = correlation_fidelity(ref, cand, num_cols)
        c2st = real_vs_synthetic_auc(
            ref,
            cand,
            num_cols,
            cat_cols,
            seed=seed,
            n_splits=n_splits,
            max_per_class=max_per_class,
        )
        return {
            "mean_ks": num_m["mean_ks"],
            "max_ks": num_m["max_ks"],
            "mean_wasserstein_norm": num_m["mean_wasserstein_norm"],
            "max_wasserstein_norm": num_m["max_wasserstein_norm"],
            "mean_tvd": cat_m["mean_tvd"],
            "max_tvd": cat_m["max_tvd"],
            **corr_m,
            **c2st,
            "numeric_per_column": num_m["per_column"],
            "categorical_per_column": cat_m["per_column"],
        }

    synth_vs_later = _pair_metrics(real_later_fraud, synth_fraud)
    drift_floor = _pair_metrics(real_later_fraud, real_train_fraud)

    return {
        "synth_vs_later": synth_vs_later,
        "drift_floor_train_vs_later": drift_floor,
        "delta_vs_drift_floor": {
            "mean_ks": float(synth_vs_later["mean_ks"] - drift_floor["mean_ks"]),
            "mean_wasserstein_norm": float(
                synth_vs_later["mean_wasserstein_norm"] - drift_floor["mean_wasserstein_norm"]
            ),
            "mean_tvd": float(synth_vs_later["mean_tvd"] - drift_floor["mean_tvd"]),
            "corr_mae": float(synth_vs_later["corr_mae"] - drift_floor["corr_mae"]),
            "c2st_roc_auc_mean": float(
                synth_vs_later["c2st_roc_auc_mean"] - drift_floor["c2st_roc_auc_mean"]
            ),
        },
    }
