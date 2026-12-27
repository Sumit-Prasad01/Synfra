"""SDV 2.x single-table generator wrappers: CTGAN (V1) and TVAE (V2)."""

from __future__ import annotations

import json
import math
import time
from abc import abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
from sdv.utils import load_synthesizer

from src.config import (
    CTGAN_BATCH_SIZE,
    CTGAN_DISCRIMINATOR_DIM,
    CTGAN_EPOCHS,
    CTGAN_GENERATOR_DIM,
    CTGAN_LOG_TRANSFORM_COLS,
    CTGAN_PAC,
    PROTECTED_COLS,
    TARGET_COL,
    TVAE_BATCH_SIZE,
    TVAE_COMPRESS_DIMS,
    TVAE_DECOMPRESS_DIMS,
    TVAE_EMBEDDING_DIM,
    TVAE_EPOCHS,
    TVAE_LOG_TRANSFORM_COLS,
    TVAE_LOSS_FACTOR,
)
from src.models.generators.base import (
    BaseGenerator,
    seed_everything,
    unwrap_columns_schema,
)

_TABLE_NAME = "fraud_train"


def resolve_ctgan_batch_size(n_rows: int, requested_batch_size: int, pac: int) -> int:
    """Clamp batch_size to be even, divisible by ``pac``, and strictly <= ``n_rows``."""
    step = math.lcm(2, int(pac))
    if n_rows < step:
        raise ValueError(
            f"Need at least {step} rows for CTGAN with pac={pac}, got {n_rows}."
        )
    capped = min(int(requested_batch_size), int(n_rows))
    clamped = (capped // step) * step
    if clamped < step:
        clamped = step
    return int(clamped)


def resolve_even_batch_size(n_rows: int, requested_batch_size: int) -> int:
    """Clamp batch_size to be even and <= ``n_rows`` (minimum 2)."""
    if n_rows < 2:
        raise ValueError(f"Need at least 2 rows for TVAE, got {n_rows}.")
    capped = min(int(requested_batch_size), int(n_rows))
    return int(max(2, (capped // 2) * 2))


def build_sdv_metadata(cols_schema: dict[str, dict[str, Any]], columns: list[str]) -> Metadata:
    """Build explicit SDV Metadata from schema.json without relying on auto-detection."""
    metadata = Metadata()
    metadata.add_table(_TABLE_NAME)
    for col in columns:
        rule = cols_schema[col]
        if rule["type"] == "categorical":
            metadata.add_column(col, table_name=_TABLE_NAME, sdtype="categorical")
        else:
            metadata.add_column(col, table_name=_TABLE_NAME, sdtype="numerical")
    return metadata


def extract_fraud_train_features(
    readable_train_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    protected_cols: tuple[str, ...] = PROTECTED_COLS,
) -> pd.DataFrame:
    """Return readable fraud-only feature rows with protected ID/time/target columns removed."""
    if target_col not in readable_train_df.columns:
        raise ValueError(f"Missing target column '{target_col}'.")
    fraud = readable_train_df.loc[readable_train_df[target_col] == 1]
    drop_cols = [c for c in protected_cols if c in fraud.columns]
    return fraud.drop(columns=drop_cols).reset_index(drop=True)


def extract_legit_train_features(
    readable_train_df: pd.DataFrame,
    subsample: int | None = None,
    seed: int = 42,
    target_col: str = TARGET_COL,
    protected_cols: tuple[str, ...] = PROTECTED_COLS,
) -> pd.DataFrame:
    """Return readable legitimate-only feature rows (optionally seeded subsample for TSTR)."""
    if target_col not in readable_train_df.columns:
        raise ValueError(f"Missing target column '{target_col}'.")
    legit = readable_train_df.loc[readable_train_df[target_col] == 0]
    drop_cols = [c for c in protected_cols if c in legit.columns]
    out = legit.drop(columns=drop_cols).reset_index(drop=True)
    if subsample is not None and len(out) > int(subsample):
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(len(out), size=int(subsample), replace=False))
        out = out.iloc[idx].reset_index(drop=True)
    return out


class _BaseSDVGenerator(BaseGenerator):
    """Shared SDV 2.2.1 preprocessing, explicit metadata, int64 rounding, and persistence."""

    def __init__(
        self,
        epochs: int,
        batch_size: int,
        enable_gpu: bool | None,
        log_transform_cols: tuple[str, ...],
        enforce_min_max_values: bool,
        enforce_rounding: bool,
        verbose: bool,
    ) -> None:
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.enable_gpu = torch.cuda.is_available() if enable_gpu is None else bool(enable_gpu)
        self.log_transform_cols = tuple(log_transform_cols)
        self.enforce_min_max_values = bool(enforce_min_max_values)
        self.enforce_rounding = bool(enforce_rounding)
        self.verbose = bool(verbose)

        self.synthesizer_: Any = None
        self.columns_: list[str] = []
        self.dtypes_: dict[str, str] = {}
        self.active_log_cols_: list[str] = []
        self.effective_batch_size_: int = 0
        self.seed_: int | None = None
        self.fit_time_sec_: float = 0.0
        self.peak_vram_mb_: float | None = None

    def _check_fitted(self) -> None:
        if self.synthesizer_ is None:
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted or loaded before sampling/saving."
            )

    @abstractmethod
    def _resolve_batch_size(self, n_rows: int) -> int: ...

    @abstractmethod
    def _build_synthesizer(self, metadata: Metadata, effective_batch_size: int) -> Any: ...

    @abstractmethod
    def _extra_meta(self) -> dict[str, Any]: ...

    def fit(self, df: pd.DataFrame, schema: dict[str, Any], seed: int) -> "_BaseSDVGenerator":
        forbidden = [c for c in PROTECTED_COLS if c in df.columns]
        if forbidden:
            raise ValueError(
                f"{self.__class__.__name__}.fit must not receive protected columns {forbidden}; "
                "use extract_fraud_train_features() / extract_legit_train_features()."
            )

        cols_schema = unwrap_columns_schema(schema)
        missing = [c for c in df.columns if c not in cols_schema]
        if missing:
            raise ValueError(f"Columns missing from schema: {missing}")

        seed_everything(seed)
        self.seed_ = int(seed)
        self.columns_ = list(df.columns)
        self.dtypes_ = {col: str(df[col].dtype) for col in self.columns_}
        self.effective_batch_size_ = self._resolve_batch_size(len(df))

        train_frame = df.copy()
        self.active_log_cols_ = []
        for col in self.log_transform_cols:
            if col in train_frame.columns and cols_schema[col]["type"] == "numeric":
                if float(cols_schema[col]["min"]) >= 0.0 and float(train_frame[col].min()) >= 0.0:
                    train_frame[col] = np.log1p(train_frame[col].to_numpy(dtype="float64"))
                    self.active_log_cols_.append(col)

        for col in self.columns_:
            rule = cols_schema[col]
            if rule["type"] == "categorical":
                train_frame[col] = train_frame[col].astype("object")
            elif rule.get("integer") and col not in self.active_log_cols_:
                vals = train_frame[col].to_numpy(dtype="float64", na_value=np.nan)
                if np.all(np.isfinite(vals)) and np.all(np.isclose(vals % 1, 0.0, atol=1e-6)):
                    # SDV 2.2.1 enforces integer rounding natively only for integer dtypes (not float32).
                    train_frame[col] = np.rint(vals).astype("int64")

        metadata = build_sdv_metadata(cols_schema, self.columns_)
        self.synthesizer_ = self._build_synthesizer(metadata, self.effective_batch_size_)

        use_cuda_stats = self.enable_gpu and torch.cuda.is_available()
        if use_cuda_stats:
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        self.synthesizer_.fit({_TABLE_NAME: train_frame})
        self.fit_time_sec_ = float(time.perf_counter() - t0)
        self.peak_vram_mb_ = (
            float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            if use_cuda_stats
            else None
        )
        return self

    def sample(self, n: int) -> pd.DataFrame:
        self._check_fitted()
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}.")
        if n == 0:
            return pd.DataFrame(columns=self.columns_)

        synth = self.synthesizer_.sample(num_rows=int(n), main_table_name=_TABLE_NAME)
        if isinstance(synth, dict):
            synth = synth[_TABLE_NAME]
        synth = synth[self.columns_].copy().reset_index(drop=True)

        for col in self.active_log_cols_:
            vals = np.expm1(synth[col].to_numpy(dtype="float64"))
            synth[col] = np.clip(vals, 0.0, None)

        for col, dtype_str in self.dtypes_.items():
            if dtype_str in ("object", "string", "str"):
                synth[col] = synth[col].astype("object")
            else:
                synth[col] = synth[col].astype(dtype_str)

        return synth

    def save(self, path: str | Path) -> Path:
        self._check_fitted()
        out_dir = Path(path)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.synthesizer_.save(filepath=str(out_dir / "sdv_model.pkl"))
        meta = {
            "class": self.__class__.__name__,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "effective_batch_size": self.effective_batch_size_,
            "enable_gpu": self.enable_gpu,
            "log_transform_cols": list(self.log_transform_cols),
            "active_log_cols": list(self.active_log_cols_),
            "enforce_min_max_values": self.enforce_min_max_values,
            "enforce_rounding": self.enforce_rounding,
            "columns": self.columns_,
            "dtypes": self.dtypes_,
            "seed": self.seed_,
            "fit_time_sec": self.fit_time_sec_,
            "peak_vram_mb": self.peak_vram_mb_,
            **self._extra_meta(),
        }
        (out_dir / "wrapper_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    def _restore_common_meta(self, meta: dict[str, Any], in_dir: Path) -> None:
        self.synthesizer_ = load_synthesizer(filepath=str(in_dir / "sdv_model.pkl"))
        self.columns_ = list(meta["columns"])
        self.dtypes_ = dict(meta["dtypes"])
        self.active_log_cols_ = list(meta["active_log_cols"])
        self.effective_batch_size_ = int(meta["effective_batch_size"])
        self.seed_ = meta["seed"]
        self.fit_time_sec_ = float(meta["fit_time_sec"])
        self.peak_vram_mb_ = meta["peak_vram_mb"]


class CTGANGenerator(_BaseSDVGenerator):
    """SDV 2.2.1 CTGANSynthesizer wrapper (V1)."""

    def __init__(
        self,
        epochs: int = CTGAN_EPOCHS,
        batch_size: int = CTGAN_BATCH_SIZE,
        pac: int = CTGAN_PAC,
        generator_dim: tuple[int, ...] = CTGAN_GENERATOR_DIM,
        discriminator_dim: tuple[int, ...] = CTGAN_DISCRIMINATOR_DIM,
        enable_gpu: bool | None = None,
        log_transform_cols: tuple[str, ...] = CTGAN_LOG_TRANSFORM_COLS,
        enforce_min_max_values: bool = True,
        enforce_rounding: bool = True,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            enable_gpu=enable_gpu,
            log_transform_cols=log_transform_cols,
            enforce_min_max_values=enforce_min_max_values,
            enforce_rounding=enforce_rounding,
            verbose=verbose,
        )
        self.pac = int(pac)
        self.generator_dim = tuple(int(d) for d in generator_dim)
        self.discriminator_dim = tuple(int(d) for d in discriminator_dim)

    def _resolve_batch_size(self, n_rows: int) -> int:
        return resolve_ctgan_batch_size(n_rows, self.batch_size, self.pac)

    def _build_synthesizer(self, metadata: Metadata, effective_batch_size: int) -> CTGANSynthesizer:
        return CTGANSynthesizer(
            metadata=metadata,
            enforce_min_max_values=self.enforce_min_max_values,
            enforce_rounding=self.enforce_rounding,
            generator_dim=self.generator_dim,
            discriminator_dim=self.discriminator_dim,
            batch_size=effective_batch_size,
            epochs=self.epochs,
            pac=self.pac,
            verbose=self.verbose,
            enable_gpu=self.enable_gpu,
        )

    def _extra_meta(self) -> dict[str, Any]:
        return {
            "pac": self.pac,
            "generator_dim": list(self.generator_dim),
            "discriminator_dim": list(self.discriminator_dim),
        }

    @classmethod
    def load(cls, path: str | Path) -> "CTGANGenerator":
        in_dir = Path(path)
        meta = json.loads((in_dir / "wrapper_meta.json").read_text(encoding="utf-8"))
        gen = cls(
            epochs=meta["epochs"],
            batch_size=meta["batch_size"],
            pac=meta["pac"],
            generator_dim=tuple(meta["generator_dim"]),
            discriminator_dim=tuple(meta["discriminator_dim"]),
            enable_gpu=meta["enable_gpu"],
            log_transform_cols=tuple(meta["log_transform_cols"]),
            enforce_min_max_values=meta["enforce_min_max_values"],
            enforce_rounding=meta["enforce_rounding"],
        )
        gen._restore_common_meta(meta, in_dir)
        return gen


class TVAEGenerator(_BaseSDVGenerator):
    """SDV 2.2.1 TVAESynthesizer wrapper (V2, Phase 2.1)."""

    def __init__(
        self,
        epochs: int = TVAE_EPOCHS,
        batch_size: int = TVAE_BATCH_SIZE,
        embedding_dim: int = TVAE_EMBEDDING_DIM,
        compress_dims: tuple[int, ...] = TVAE_COMPRESS_DIMS,
        decompress_dims: tuple[int, ...] = TVAE_DECOMPRESS_DIMS,
        loss_factor: int = TVAE_LOSS_FACTOR,
        enable_gpu: bool | None = None,
        log_transform_cols: tuple[str, ...] = TVAE_LOG_TRANSFORM_COLS,
        enforce_min_max_values: bool = True,
        enforce_rounding: bool = True,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            epochs=epochs,
            batch_size=batch_size,
            enable_gpu=enable_gpu,
            log_transform_cols=log_transform_cols,
            enforce_min_max_values=enforce_min_max_values,
            enforce_rounding=enforce_rounding,
            verbose=verbose,
        )
        self.embedding_dim = int(embedding_dim)
        self.compress_dims = tuple(int(d) for d in compress_dims)
        self.decompress_dims = tuple(int(d) for d in decompress_dims)
        self.loss_factor = int(loss_factor)

    def _resolve_batch_size(self, n_rows: int) -> int:
        return resolve_even_batch_size(n_rows, self.batch_size)

    def _build_synthesizer(self, metadata: Metadata, effective_batch_size: int) -> TVAESynthesizer:
        return TVAESynthesizer(
            metadata=metadata,
            enforce_min_max_values=self.enforce_min_max_values,
            enforce_rounding=self.enforce_rounding,
            embedding_dim=self.embedding_dim,
            compress_dims=self.compress_dims,
            decompress_dims=self.decompress_dims,
            batch_size=effective_batch_size,
            epochs=self.epochs,
            loss_factor=self.loss_factor,
            verbose=self.verbose,
            enable_gpu=self.enable_gpu,
        )

    def _extra_meta(self) -> dict[str, Any]:
        return {
            "embedding_dim": self.embedding_dim,
            "compress_dims": list(self.compress_dims),
            "decompress_dims": list(self.decompress_dims),
            "loss_factor": self.loss_factor,
        }

    @classmethod
    def load(cls, path: str | Path) -> "TVAEGenerator":
        in_dir = Path(path)
        meta = json.loads((in_dir / "wrapper_meta.json").read_text(encoding="utf-8"))
        gen = cls(
            epochs=meta["epochs"],
            batch_size=meta["batch_size"],
            embedding_dim=meta["embedding_dim"],
            compress_dims=tuple(meta["compress_dims"]),
            decompress_dims=tuple(meta["decompress_dims"]),
            loss_factor=meta["loss_factor"],
            enable_gpu=meta["enable_gpu"],
            log_transform_cols=tuple(meta["log_transform_cols"]),
            enforce_min_max_values=meta["enforce_min_max_values"],
            enforce_rounding=meta["enforce_rounding"],
        )
        gen._restore_common_meta(meta, in_dir)
        return gen
