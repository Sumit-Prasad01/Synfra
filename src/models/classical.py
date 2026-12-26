"""V1 classical imbalance baselines: no resampling, class weights, and train-only SMOTENC."""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC

from src.config import TARGET_COL


def compute_class_weight(y_train: np.ndarray | pd.Series) -> float:
    """Return fixed ``scale_pos_weight = n_neg / n_pos`` computed strictly on train."""
    y = np.asarray(y_train)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Train target must contain both classes, got n_pos={n_pos}, n_neg={n_neg}.")
    return float(n_neg / n_pos)


def prepare_no_resampling(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Raw train baseline with ``scale_pos_weight = 1.0``."""
    return X_train, np.asarray(y_train, dtype="int8"), 1.0


def prepare_class_weights(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Class-weights baseline with fixed ``scale_pos_weight = n_neg / n_pos``."""
    y = np.asarray(y_train, dtype="int8")
    return X_train, y, compute_class_weight(y)


def prepare_smotenc(
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    ratio: float,
    seed: int,
    categorical_features: list[str] | None = None,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Apply SMOTENC (or SMOTE if no categoricals) strictly on train.

    Ratio ``r`` means ``round(r * n_fraud)`` **new** synthetic fraud rows (same meaning as
    generators), corresponding to ``sampling_strategy = (n_fraud * (1 + r)) / n_legit``.
    Uses an exact integer target dict ``{1: n_fraud + round(r * n_fraud)}`` to avoid float rounding.
    """
    if ratio <= 0:
        raise ValueError(f"SMOTENC ratio must be > 0, got {ratio}.")

    y = np.asarray(y_train, dtype="int8")
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < 2:
        raise ValueError(f"Need at least 2 positive rows for SMOTENC, got {n_pos}.")

    n_new = int(round(ratio * n_pos))
    if n_new < 1:
        raise ValueError(f"ratio={ratio} with n_pos={n_pos} produced 0 new rows.")
    target_pos = n_pos + n_new
    if target_pos > n_neg:
        raise ValueError(
            f"Target minority count ({target_pos}) exceeds majority count ({n_neg}) for ratio={ratio}."
        )

    eff_k = min(k_neighbors, n_pos - 1)
    cat_cols = [c for c in (categorical_features or []) if c in X_train.columns]
    cat_indices = [X_train.columns.get_loc(c) for c in cat_cols]

    if cat_indices:
        sampler = SMOTENC(
            categorical_features=cat_indices,
            sampling_strategy={1: target_pos},
            k_neighbors=eff_k,
            random_state=int(seed),
        )
    else:
        sampler = SMOTE(
            sampling_strategy={1: target_pos},
            k_neighbors=eff_k,
            random_state=int(seed),
        )

    X_res, y_res = sampler.fit_resample(X_train, y)
    # Preserve original column order and compact numeric/category integer dtypes.
    if not isinstance(X_res, pd.DataFrame):
        X_res = pd.DataFrame(X_res, columns=X_train.columns)
    for col in cat_cols:
        if pd.api.types.is_integer_dtype(X_train[col]):
            X_res[col] = X_res[col].astype(X_train[col].dtype)
    for col in X_train.columns:
        if col not in cat_cols and X_train[col].dtype == np.float32:
            X_res[col] = X_res[col].astype("float32")

    return X_res, np.asarray(y_res, dtype="int8"), 1.0


def prepare_classical_train(
    method: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    seed: int,
    ratio: float | None = None,
    categorical_features: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Dispatch classical baseline preparation by method name ('none', 'class_weights', 'smotenc')."""
    key = method.lower()
    if key == "none":
        return prepare_no_resampling(X_train, y_train)
    if key == "class_weights":
        return prepare_class_weights(X_train, y_train)
    if key in ("smote", "smotenc"):
        if ratio is None:
            raise ValueError(f"ratio is required for method='{method}'.")
        return prepare_smotenc(
            X_train,
            y_train,
            ratio=ratio,
            seed=seed,
            categorical_features=categorical_features,
        )
    raise ValueError(f"Unknown classical method '{method}'. Expected one of: none, class_weights, smotenc.")
