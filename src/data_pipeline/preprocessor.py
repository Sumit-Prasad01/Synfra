"""Train-only feature selection, imputation, frequency encoding, and schema serialization."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import (
    ADD_MISSING_INDICATORS,
    CORE_FEATURES,
    CORR_THRESHOLD,
    FEATURE_SELECTION_SEED,
    FREQ_ENCODE_COLS,
    MAX_FEATURES,
    MIN_FEATURES,
    MISSING_SENTINEL,
    MISSING_THRESHOLD,
    PROCESSED_DIR,
    PROTECTED_COLS,
    TARGET_COL,
    UNKNOWN_SENTINEL,
)

_V_COL_RE = re.compile(r"^V(\d+)$")


def _normalize_id_series(series: pd.Series) -> pd.Series:
    """Convert an identifier column to canonical string keys with missing as its own level."""
    out = pd.Series(MISSING_SENTINEL, index=series.index, dtype="object")
    mask = series.notna()
    if not mask.any():
        return out

    vals = series.loc[mask]
    if pd.api.types.is_numeric_dtype(vals):
        arr = vals.to_numpy(dtype="float64", na_value=np.nan)
        is_int_like = np.isfinite(arr) & (np.abs(arr) < 9e18) & (np.floor(arr) == arr)
        str_vals = vals.astype(str).to_numpy(dtype="object")
        if is_int_like.any():
            int_strs = np.asarray(
                arr[is_int_like].astype("int64").astype(str), dtype="object"
            )
            str_vals[is_int_like] = int_strs
        out.loc[mask] = str_vals
    else:
        out.loc[mask] = vals.astype(str).str.strip().to_numpy(dtype="object")
    return out


def _is_integer_like_series(series: pd.Series) -> bool:
    """Return True if all finite non-null values in a numeric series are whole numbers."""
    vals = series.dropna().to_numpy(dtype="float64", na_value=np.nan)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return False
    return bool(np.all(np.floor(vals) == vals))


def _max_abs_pearson_corr(
    candidate: np.ndarray,
    picked_arrays: list[tuple[str, np.ndarray]],
) -> tuple[float, str | None]:
    """Compute max |Pearson r| using pairwise finite observations against already-picked columns."""
    max_corr = 0.0
    max_col: str | None = None
    cand_finite = np.isfinite(candidate)

    for col_name, picked in picked_arrays:
        mask = cand_finite & np.isfinite(picked)
        if mask.sum() < 3:
            continue
        x = candidate[mask].astype("float64", copy=False)
        y = picked[mask].astype("float64", copy=False)
        x_c = x - x.mean()
        y_c = y - y.mean()
        denom = float(np.sqrt(np.dot(x_c, x_c) * np.dot(y_c, y_c)))
        if denom == 0.0:
            continue
        r = abs(float(np.dot(x_c, y_c) / denom))
        if r > max_corr:
            max_corr = r
            max_col = col_name

    return max_corr, max_col


def _v_sort_key(col: str) -> tuple[int, str]:
    match = _V_COL_RE.match(col)
    if match:
        return (int(match.group(1)), col)
    return (10**9, col)


class FraudPreprocessor:
    """Strict train-only feature selector and dual-view preprocessor (readable + encoded).

    - ``transform(df)`` produces the **readable** frame used by generators and fidelity checks:
      ``card1``, ``card2``, ``addr1`` are already frequency-encoded (missing as its own level,
      unseen as ``0.0``), other numeric columns are train-median imputed, and remaining
      categorical columns stay strings with ``"__missing__"`` / ``"__unknown__"`` sentinels.
    - ``encode(readable_df)`` derives the **classifier-ready** frame with remaining categoricals
      ordinal-encoded (fit strictly on train; unseen mapped to ``len(train_categories)``).
    """

    def __init__(
        self,
        missing_threshold: float = MISSING_THRESHOLD,
        min_features: int = MIN_FEATURES,
        max_features: int = MAX_FEATURES,
        corr_threshold: float = CORR_THRESHOLD,
        feature_selection_seed: int = FEATURE_SELECTION_SEED,
        freq_encode_cols: tuple[str, ...] = FREQ_ENCODE_COLS,
        core_features: tuple[str, ...] = CORE_FEATURES,
        add_missing_indicators: bool = ADD_MISSING_INDICATORS,
        target_col: str = TARGET_COL,
        protected_cols: tuple[str, ...] = PROTECTED_COLS,
        enforce_feature_bounds: bool = True,
    ) -> None:
        self.missing_threshold = missing_threshold
        self.min_features = min_features
        self.max_features = max_features
        self.corr_threshold = corr_threshold
        self.feature_selection_seed = feature_selection_seed
        self.freq_encode_cols = tuple(freq_encode_cols)
        self.core_features = tuple(core_features)
        self.add_missing_indicators = add_missing_indicators
        self.target_col = target_col
        self.protected_cols = tuple(protected_cols)
        self.enforce_feature_bounds = enforce_feature_bounds

        # Fitted state (strictly from train).
        self.selected_features_: list[str] = []
        self.base_features_: list[str] = []
        self.missing_indicator_cols_: list[str] = []
        self.numeric_features_: list[str] = []
        self.categorical_features_: list[str] = []
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.medians_: dict[str, float] = {}
        self.categories_: dict[str, list[str]] = {}
        self.ordinal_maps_: dict[str, dict[str, int]] = {}
        self.selection_report_: dict[str, Any] = {}
        self.schema_: dict[str, Any] = {}
        self._is_fitted: bool = False

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("FraudPreprocessor must be fitted on train before calling transform/encode.")

    def _compute_freq_map(self, series: pd.Series) -> dict[str, float]:
        norm = _normalize_id_series(series)
        vc = norm.value_counts(normalize=True, dropna=False)
        return {str(k): float(v) for k, v in vc.items()}

    def _apply_freq_map(self, series: pd.Series, freq_map: dict[str, float]) -> pd.Series:
        norm = _normalize_id_series(series)
        return norm.map(freq_map).fillna(0.0).astype("float32")

    def _is_categorical_col(self, df: pd.DataFrame, col: str) -> bool:
        if col in self.freq_encode_cols:
            return False
        dtype = df[col].dtype
        return (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        )

    def _compute_xgb_gain(
        self,
        train_df: pd.DataFrame,
        candidate_cols: list[str],
        temp_freq_maps: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        y = train_df[self.target_col].to_numpy()
        if len(np.unique(y)) < 2:
            raise ValueError("Train target must contain both classes for XGBoost gain feature selection.")

        x = train_df[candidate_cols].copy()
        for col in candidate_cols:
            if col in self.freq_encode_cols:
                x[col] = self._apply_freq_map(x[col], temp_freq_maps[col])
            elif self._is_categorical_col(x, col):
                x[col] = x[col].astype("object").where(x[col].notna(), np.nan).astype("category")

        dtrain = xgb.DMatrix(x, label=y, enable_categorical=True)
        params = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "device": "cpu",
            "nthread": 1,  # Deterministic train-only feature ranking across runs.
            "learning_rate": 0.05,
            "max_depth": 6,
            "seed": int(self.feature_selection_seed),
            "verbosity": 0,
        }
        booster = xgb.train(params=params, dtrain=dtrain, num_boost_round=200)
        raw_scores = booster.get_score(importance_type="total_gain")
        return {col: float(raw_scores.get(col, 0.0)) for col in candidate_cols}

    def _select_features(self, train_df: pd.DataFrame) -> None:
        protected = set(self.protected_cols)
        candidates = [c for c in train_df.columns if c not in protected]

        # 1. Drop columns with > missing_threshold missing values on train.
        dropped_high_missing: list[str] = []
        after_missing: list[str] = []
        for col in candidates:
            miss_rate = float(train_df[col].isna().mean())
            if miss_rate > self.missing_threshold:
                dropped_high_missing.append(col)
            else:
                after_missing.append(col)

        # 2. Drop constant columns on train.
        dropped_constant: list[str] = []
        surviving: list[str] = []
        for col in after_missing:
            if int(train_df[col].nunique(dropna=True)) <= 1:
                dropped_constant.append(col)
            else:
                surviving.append(col)

        surviving_set = set(surviving)
        core_surviving = [c for c in self.core_features if c in surviving_set]
        v_surviving = sorted(
            [c for c in surviving if _V_COL_RE.match(c) and c not in core_surviving],
            key=_v_sort_key,
        )

        # Prepare train-only frequency maps for any surviving freq-encoded cols.
        temp_freq_maps: dict[str, dict[str, float]] = {
            c: self._compute_freq_map(train_df[c])
            for c in self.freq_encode_cols
            if c in surviving_set
        }

        all_rank_cols = core_surviving + v_surviving
        if not all_rank_cols:
            raise ValueError("No candidate features survived missingness and constant filtering.")

        # 3. Rank surviving candidates with deterministic train-only XGBoost total gain.
        gains = self._compute_xgb_gain(train_df, all_rank_cols, temp_freq_maps)

        # Reserve room if missing indicators are explicitly enabled.
        max_base_features = self.max_features
        indicator_candidates: list[str] = []
        if self.add_missing_indicators:
            for col in core_surviving:
                if train_df[col].isna().any():
                    indicator_candidates.append(col)
            # Cap indicators so we still keep base features; never exceed max_features total.
            max_indicators = max(0, self.max_features - max(self.min_features, min(len(core_surviving), self.max_features)))
            indicator_candidates = sorted(
                indicator_candidates,
                key=lambda c: (-gains.get(c, 0.0), c),
            )[:max_indicators]
            max_base_features = self.max_features - len(indicator_candidates)

        # 4. Start from surviving core features (capped by XGBoost gain if > max_base_features).
        if len(core_surviving) <= max_base_features:
            selected_base = list(core_surviving)
        else:
            selected_base = sorted(core_surviving, key=lambda c: (-gains.get(c, 0.0), c))[:max_base_features]

        # Build numeric array cache (float32) for correlation deduplication on train.
        picked_numeric: list[tuple[str, np.ndarray]] = []
        for col in selected_base:
            if col in self.freq_encode_cols:
                arr = self._apply_freq_map(train_df[col], temp_freq_maps[col]).to_numpy(dtype="float32")
                picked_numeric.append((col, arr))
            elif not self._is_categorical_col(train_df, col):
                arr = train_df[col].to_numpy(dtype="float32", na_value=np.nan)
                picked_numeric.append((col, arr))

        # 5. Fill remaining slots with top V* columns by XGBoost gain, skipping |corr| > corr_threshold.
        corr_skipped: list[dict[str, Any]] = []
        v_ranked = sorted(v_surviving, key=lambda c: (-gains.get(c, 0.0), c))

        for col in v_ranked:
            if len(selected_base) >= max_base_features:
                break
            cand_arr = train_df[col].to_numpy(dtype="float32", na_value=np.nan)
            max_r, matched_col = _max_abs_pearson_corr(cand_arr, picked_numeric)
            if max_r > self.corr_threshold:
                corr_skipped.append(
                    {
                        "column": col,
                        "correlated_with": matched_col,
                        "abs_corr": round(max_r, 6),
                        "xgb_gain": round(gains.get(col, 0.0), 6),
                    }
                )
                continue
            selected_base.append(col)
            picked_numeric.append((col, cand_arr))

        indicator_cols = [f"{c}__isna" for c in indicator_candidates if c in selected_base]
        selected_all = selected_base + indicator_cols

        if self.enforce_feature_bounds and not (self.min_features <= len(selected_all) <= self.max_features):
            raise ValueError(
                f"Selected {len(selected_all)} features, expected [{self.min_features}, {self.max_features}]."
            )

        self.base_features_ = selected_base
        self.missing_indicator_cols_ = indicator_cols
        self.selected_features_ = selected_all
        self.selection_report_ = {
            "feature_selection_method": "core_plus_xgb_gain_with_corr_dedup",
            "feature_selection_seed": int(self.feature_selection_seed),
            "missing_threshold": float(self.missing_threshold),
            "corr_threshold": float(self.corr_threshold),
            "add_missing_indicators": bool(self.add_missing_indicators),
            "n_core_surviving": len(core_surviving),
            "n_v_surviving": len(v_surviving),
            "dropped_high_missing": dropped_high_missing,
            "dropped_constant": dropped_constant,
            "corr_skipped": corr_skipped,
            "selected_v_gains": {
                c: round(gains.get(c, 0.0), 6) for c in selected_base if _V_COL_RE.match(c)
            },
            "all_candidate_gains_top25": dict(
                sorted(gains.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
            ),
        }

    def fit(self, train_df: pd.DataFrame) -> "FraudPreprocessor":
        """Fit feature selection, imputers, frequency maps, categories, and schema on train only."""
        if self.target_col not in train_df.columns:
            raise ValueError(f"Missing target column '{self.target_col}' in train_df.")

        self._select_features(train_df)

        self.freq_maps_ = {}
        self.medians_ = {}
        self.categories_ = {}
        self.ordinal_maps_ = {}
        self.numeric_features_ = []
        self.categorical_features_ = []

        columns_schema: dict[str, dict[str, Any]] = {}

        for col in self.base_features_:
            if col in self.freq_encode_cols:
                freq_map = self._compute_freq_map(train_df[col])
                encoded_train = self._apply_freq_map(train_df[col], freq_map)
                self.freq_maps_[col] = freq_map
                self.numeric_features_.append(col)
                columns_schema[col] = {
                    "type": "numeric",
                    "min": float(encoded_train.min()),
                    "max": float(encoded_train.max()),
                    "integer": False,  # Frequency-encoded IDs are always continuous floats.
                    "categories": None,
                }
            elif self._is_categorical_col(train_df, col):
                filled = train_df[col].astype("object").where(train_df[col].notna(), MISSING_SENTINEL).astype(str)
                cats = sorted(filled.unique().tolist())
                self.categories_[col] = cats
                self.ordinal_maps_[col] = {cat: idx for idx, cat in enumerate(cats)}
                self.categorical_features_.append(col)
                columns_schema[col] = {
                    "type": "categorical",
                    "min": None,
                    "max": None,
                    "integer": None,
                    "categories": cats,
                }
            else:
                raw = train_df[col].to_numpy(dtype="float64", na_value=np.nan)
                finite = raw[np.isfinite(raw)]
                if finite.size == 0:
                    raise ValueError(f"Numeric column '{col}' has no finite values in train.")
                median_val = float(np.median(finite))
                self.medians_[col] = median_val
                self.numeric_features_.append(col)
                columns_schema[col] = {
                    "type": "numeric",
                    "min": float(np.min(finite)),
                    "max": float(np.max(finite)),
                    "integer": _is_integer_like_series(train_df[col]),
                    "categories": None,
                }

        for ind_col in self.missing_indicator_cols_:
            self.numeric_features_.append(ind_col)
            columns_schema[ind_col] = {
                "type": "numeric",
                "min": 0.0,
                "max": 1.0,
                "integer": True,
                "categories": None,
            }

        self.schema_ = {
            "meta": {
                **self.selection_report_,
                "freq_encoded_columns": [c for c in self.freq_encode_cols if c in self.base_features_],
                "freq_encoding_scheme": "normalized_train_frequency_missing_as_level_unseen_0",
                "missing_sentinel": MISSING_SENTINEL,
                "unknown_sentinel": UNKNOWN_SENTINEL,
                "protected_columns": list(self.protected_cols),
                "n_features": len(self.selected_features_),
                "selected_features": list(self.selected_features_),
                "numeric_features": list(self.numeric_features_),
                "categorical_features": list(self.categorical_features_),
            },
            "columns": columns_schema,
        }
        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a split into the readable frame (generators & fidelity input)."""
        self._check_fitted()

        missing_base = [c for c in self.base_features_ if c not in df.columns]
        if missing_base:
            raise ValueError(f"Missing required feature columns in transform input: {missing_base}")

        out_cols: dict[str, Any] = {}
        # Keep protected columns (TransactionID, TransactionDT, isFraud) untouched in original integer dtypes.
        for col in self.protected_cols:
            if col in df.columns:
                out_cols[col] = df[col].reset_index(drop=True)

        for col in self.base_features_:
            s = df[col].reset_index(drop=True)
            if col in self.freq_maps_:
                out_cols[col] = self._apply_freq_map(s, self.freq_maps_[col])
            elif col in self.categories_:
                filled = s.astype("object").where(s.notna(), MISSING_SENTINEL).astype(str)
                valid_set = set(self.categories_[col])
                # Preserve __missing__ sentinel for missing entries; map unseen non-missing to __unknown__.
                cleaned = filled.where(filled.isin(valid_set) | (filled == MISSING_SENTINEL), UNKNOWN_SENTINEL)
                out_cols[col] = cleaned.astype("object")
            else:
                filled = s.fillna(self.medians_[col])
                out_cols[col] = filled.astype("float32")

        for ind_col in self.missing_indicator_cols_:
            src_col = ind_col.removesuffix("__isna")
            out_cols[ind_col] = df[src_col].isna().astype("int8").reset_index(drop=True)

        return pd.DataFrame(out_cols)

    def encode(self, readable_df: pd.DataFrame) -> pd.DataFrame:
        """Convert a readable preprocessed frame into a classifier-ready frame.

        Remaining categorical columns are ordinal-encoded using train-fitted mappings;
        unseen values (including ``"__unknown__"`` or unexpected ``"__missing__"``) map to
        ``len(train_categories)``. Column set and row count stay identical to ``readable_df``.
        """
        self._check_fitted()
        out = readable_df.copy()
        for col in self.categorical_features_:
            mapping = self.ordinal_maps_[col]
            unknown_code = len(self.categories_[col])
            out[col] = out[col].astype(str).map(mapping).fillna(unknown_code).astype("int32")
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train and return the readable transformed train frame."""
        return self.fit(train_df).transform(train_df)

    def save_schema(self, path: str | Path) -> Path:
        """Write schema.json to disk."""
        self._check_fitted()
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.schema_, indent=2), encoding="utf-8")
        return out_path

    @staticmethod
    def load_schema(path: str | Path) -> dict[str, Any]:
        """Load schema.json from disk."""
        return json.loads(Path(path).read_text(encoding="utf-8"))


def run_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = PROCESSED_DIR,
    preprocessor_kwargs: dict[str, Any] | None = None,
) -> tuple[
    FraudPreprocessor,
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
]:
    """Fit preprocessor on train only, write readable + encoded parquet splits and schema.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = FraudPreprocessor(**(preprocessor_kwargs or {}))
    prep.fit(train_df)

    tr_read = prep.transform(train_df)
    va_read = prep.transform(val_df)
    te_read = prep.transform(test_df)

    tr_enc = prep.encode(tr_read)
    va_enc = prep.encode(va_read)
    te_enc = prep.encode(te_read)

    tr_read.to_parquet(out_dir / "train.parquet", index=False)
    va_read.to_parquet(out_dir / "val.parquet", index=False)
    te_read.to_parquet(out_dir / "test.parquet", index=False)

    tr_enc.to_parquet(out_dir / "train_encoded.parquet", index=False)
    va_enc.to_parquet(out_dir / "val_encoded.parquet", index=False)
    te_enc.to_parquet(out_dir / "test_encoded.parquet", index=False)

    prep.save_schema(out_dir / "schema.json")
    return prep, (tr_read, va_read, te_read), (tr_enc, va_enc, te_enc)
