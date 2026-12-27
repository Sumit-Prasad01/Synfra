"""Compact PyTorch TabDDPM (Gaussian + Multinomial diffusion) for tabular fraud generation (V2).

Reference architecture (Kotelnikov et al., ICML 2023):
  - QuantileTransformer(output_distribution='normal') fit strictly on the generator's training rows.
  - Optional log1p/expm1 on heavily skewed non-negative numeric columns (default: TransactionAmt).
  - Cosine beta schedule across T timesteps.
  - Gaussian diffusion (epsilon-prediction MSE) for numeric features.
  - Multinomial diffusion (x0-logit cross-entropy + exact log-posterior sampling) for categoricals.
  - Residual MLP denoiser with sinusoidal timestep embedding.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    PROTECTED_COLS,
    TABDDPM_BATCH_SIZE,
    TABDDPM_DROPOUT,
    TABDDPM_EPOCHS,
    TABDDPM_HIDDEN_DIMS,
    TABDDPM_LOG_TRANSFORM_COLS,
    TABDDPM_LR,
    TABDDPM_STEPS,
    TABDDPM_TIME_DIM,
    TABDDPM_WEIGHT_DECAY,
)
from src.models.generators.base import (
    BaseGenerator,
    seed_everything,
    unwrap_columns_schema,
)


def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-5, max=0.999).float()


def _sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _TabDDPMMLP(nn.Module):
    """MLP denoiser conditioned on sinusoidal timestep embeddings."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        hidden_dims: tuple[int, ...] = (256, 512, 512, 256),
        time_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_num = n_num
        self.cat_cardinalities = list(cat_cardinalities)
        self.time_dim = time_dim
        in_dim = n_num + sum(cat_cardinalities)
        out_dim = n_num + sum(cat_cardinalities)

        self.in_proj = nn.Linear(in_dim, hidden_dims[0])
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, hidden_dims[0]),
        )

        layers: list[nn.Module] = []
        prev = hidden_dims[0]
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.out_proj = nn.Linear(prev, out_dim)

    def forward(self, x_in: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        t_emb = self.time_mlp(_sinusoidal_embedding(t, self.time_dim))
        h = F.silu(self.in_proj(x_in) + t_emb)
        out = self.out_proj(self.backbone(h))
        num_pred = out[:, : self.n_num] if self.n_num > 0 else out.new_empty((out.size(0), 0))
        cat_logits: list[torch.Tensor] = []
        offset = self.n_num
        for k in self.cat_cardinalities:
            cat_logits.append(out[:, offset : offset + k])
            offset += k
        return num_pred, cat_logits


def _sample_gumbel_max(log_probs: torch.Tensor) -> torch.Tensor:
    u = torch.rand_like(log_probs).clamp_(min=1e-12, max=1.0 - 1e-7)
    gumbel = -torch.log(-torch.log(u))
    return torch.argmax(log_probs + gumbel, dim=-1)


def _cat_q_log(log_x0: torch.Tensor, alpha_bar_t: torch.Tensor, k: int) -> torch.Tensor:
    """log q(c_t | c_0) = log(alpha_bar_t * x_0 + (1 - alpha_bar_t) / K)."""
    a = alpha_bar_t.unsqueeze(-1)
    log_a = torch.log(a.clamp(min=1e-12))
    log_one_minus_a = torch.log(((1.0 - a) / float(k)).clamp(min=1e-12))
    return torch.logaddexp(log_x0 + log_a, log_one_minus_a.expand_as(log_x0))


def _cat_step_log(log_xt: torch.Tensor, alpha_t: torch.Tensor, k: int) -> torch.Tensor:
    """log q(c_t | c_{t-1}) for single step transition."""
    a = alpha_t.unsqueeze(-1)
    log_a = torch.log(a.clamp(min=1e-12))
    log_one_minus_a = torch.log(((1.0 - a) / float(k)).clamp(min=1e-12))
    return torch.logaddexp(log_xt + log_a, log_one_minus_a.expand_as(log_xt))


class TabDDPMGenerator(BaseGenerator):
    """Self-contained PyTorch TabDDPM implementing BaseGenerator."""

    def __init__(
        self,
        num_timesteps: int = TABDDPM_STEPS,
        epochs: int = TABDDPM_EPOCHS,
        batch_size: int = TABDDPM_BATCH_SIZE,
        lr: float = TABDDPM_LR,
        weight_decay: float = TABDDPM_WEIGHT_DECAY,
        hidden_dims: tuple[int, ...] = TABDDPM_HIDDEN_DIMS,
        dropout: float = TABDDPM_DROPOUT,
        time_dim: int = TABDDPM_TIME_DIM,
        enable_gpu: bool | None = None,
        log_transform_cols: tuple[str, ...] = TABDDPM_LOG_TRANSFORM_COLS,
        enforce_min_max_values: bool = True,
        enforce_rounding: bool = True,
        sample_batch_size: int = 4096,
    ) -> None:
        self.num_timesteps = int(num_timesteps)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.dropout = float(dropout)
        self.time_dim = int(time_dim)
        self.enable_gpu = torch.cuda.is_available() if enable_gpu is None else bool(enable_gpu)
        self.log_transform_cols = tuple(log_transform_cols)
        self.enforce_min_max_values = bool(enforce_min_max_values)
        self.enforce_rounding = bool(enforce_rounding)
        self.sample_batch_size = int(sample_batch_size)

        # Fitted state.
        self.model_: _TabDDPMMLP | None = None
        self.qt_: QuantileTransformer | None = None
        self.columns_: list[str] = []
        self.dtypes_: dict[str, str] = {}
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.cat_categories_: dict[str, list[str]] = {}
        self.cat_cardinalities_: list[int] = []
        self.active_log_cols_: list[str] = []
        self.integer_cols_: list[str] = []
        self.bounds_: dict[str, tuple[float, float]] = {}
        self.seed_: int | None = None
        self.fit_time_sec_: float = 0.0
        self.peak_vram_mb_: float | None = None
        self.last_loss_: float | None = None

        self._betas: torch.Tensor | None = None
        self._alphas: torch.Tensor | None = None
        self._alphas_cumprod: torch.Tensor | None = None
        self._alphas_cumprod_prev: torch.Tensor | None = None
        self._posterior_var: torch.Tensor | None = None

    def _device(self) -> torch.device:
        return torch.device("cuda" if (self.enable_gpu and torch.cuda.is_available()) else "cpu")

    def _init_schedule(self, device: torch.device) -> None:
        betas = _cosine_beta_schedule(self.num_timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod).clamp(min=1e-12)
        self._betas = betas
        self._alphas = alphas
        self._alphas_cumprod = alphas_cumprod
        self._alphas_cumprod_prev = alphas_cumprod_prev
        self._posterior_var = posterior_var.clamp(min=1e-20)

    def _check_fitted(self) -> None:
        if self.model_ is None:
            raise RuntimeError("TabDDPMGenerator must be fitted or loaded before sampling/saving.")

    def fit(self, df: pd.DataFrame, schema: dict[str, Any], seed: int) -> "TabDDPMGenerator":
        forbidden = [c for c in PROTECTED_COLS if c in df.columns]
        if forbidden:
            raise ValueError(
                f"TabDDPMGenerator.fit must not receive protected columns {forbidden}."
            )

        cols_schema = unwrap_columns_schema(schema)
        missing = [c for c in df.columns if c not in cols_schema]
        if missing:
            raise ValueError(f"Columns missing from schema: {missing}")

        seed_everything(seed)
        self.seed_ = int(seed)
        self.columns_ = list(df.columns)
        self.dtypes_ = {col: str(df[col].dtype) for col in self.columns_}
        self.numeric_cols_ = [c for c in self.columns_ if cols_schema[c]["type"] != "categorical"]
        self.categorical_cols_ = [c for c in self.columns_ if cols_schema[c]["type"] == "categorical"]
        self.integer_cols_ = [c for c in self.numeric_cols_ if cols_schema[c].get("integer")]
        self.bounds_ = {
            c: (float(cols_schema[c]["min"]), float(cols_schema[c]["max"]))
            for c in self.numeric_cols_
        }

        # Numeric preprocessing (strictly fit on generator's training rows).
        self.active_log_cols_ = []
        if self.numeric_cols_:
            num_df = df[self.numeric_cols_].copy().astype("float64")
            for col in self.log_transform_cols:
                if col in num_df.columns and float(cols_schema[col]["min"]) >= 0.0 and float(num_df[col].min()) >= 0.0:
                    num_df[col] = np.log1p(num_df[col].to_numpy(dtype="float64"))
                    self.active_log_cols_.append(col)
            n_quantiles = max(10, min(1000, len(df)))
            self.qt_ = QuantileTransformer(
                output_distribution="normal",
                n_quantiles=n_quantiles,
                subsample=min(100_000, max(len(df), 10)),
                random_state=int(seed),
            )
            x_num_np = np.clip(self.qt_.fit_transform(num_df.to_numpy(dtype="float64")), -5.0, 5.0).astype("float32")
        else:
            self.qt_ = None
            x_num_np = np.empty((len(df), 0), dtype="float32")

        # Categorical preprocessing (only categories observed in training rows).
        self.cat_categories_ = {}
        self.cat_cardinalities_ = []
        cat_idx_cols: list[np.ndarray] = []
        for col in self.categorical_cols_:
            vals = df[col].astype(str)
            cats = sorted(vals.unique().tolist())
            mapping = {c: i for i, c in enumerate(cats)}
            self.cat_categories_[col] = cats
            self.cat_cardinalities_.append(len(cats))
            cat_idx_cols.append(vals.map(mapping).to_numpy(dtype="int64"))
        x_cat_np = np.stack(cat_idx_cols, axis=1) if cat_idx_cols else np.empty((len(df), 0), dtype="int64")

        device = self._device()
        self._init_schedule(device)
        assert self._alphas_cumprod is not None

        self.model_ = _TabDDPMMLP(
            n_num=len(self.numeric_cols_),
            cat_cardinalities=self.cat_cardinalities_,
            hidden_dims=self.hidden_dims,
            time_dim=self.time_dim,
            dropout=self.dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self.epochs, 1))

        dataset = TensorDataset(torch.from_numpy(x_num_np), torch.from_numpy(x_cat_np))
        eff_bs = min(self.batch_size, len(df))
        loader = DataLoader(dataset, batch_size=eff_bs, shuffle=True, drop_last=False)

        use_cuda_stats = device.type == "cuda"
        if use_cuda_stats:
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        self.model_.train()
        last_loss = 0.0
        for _ in range(self.epochs):
            epoch_loss = 0.0
            n_batches = 0
            for num_0, cat_0 in loader:
                num_0 = num_0.to(device)
                cat_0 = cat_0.to(device)
                b = num_0.size(0)
                t = torch.randint(0, self.num_timesteps, (b,), device=device, dtype=torch.long)
                a_bar = self._alphas_cumprod[t]

                # Forward numeric Gaussian diffusion.
                if num_0.size(1) > 0:
                    eps = torch.randn_like(num_0)
                    sqrt_a = torch.sqrt(a_bar).unsqueeze(1)
                    sqrt_oma = torch.sqrt(1.0 - a_bar).unsqueeze(1)
                    num_t = sqrt_a * num_0 + sqrt_oma * eps
                else:
                    eps = num_0
                    num_t = num_0

                # Forward categorical multinomial diffusion.
                cat_t_onehot_parts: list[torch.Tensor] = []
                for j, k in enumerate(self.cat_cardinalities_):
                    c0_oh = F.one_hot(cat_0[:, j], num_classes=k).float()
                    log_c0 = torch.log(c0_oh.clamp(min=1e-12))
                    log_ct = _cat_q_log(log_c0, a_bar, k)
                    ct_idx = _sample_gumbel_max(log_ct)
                    cat_t_onehot_parts.append(F.one_hot(ct_idx, num_classes=k).float())

                x_in = (
                    torch.cat([num_t, *cat_t_onehot_parts], dim=1)
                    if cat_t_onehot_parts
                    else num_t
                )
                num_pred, cat_logits = self.model_(x_in, t)

                loss = num_t.new_tensor(0.0)
                if num_0.size(1) > 0:
                    loss = loss + F.mse_loss(num_pred, eps)
                if cat_logits:
                    cat_loss = sum(
                        F.cross_entropy(logits, cat_0[:, j])
                        for j, logits in enumerate(cat_logits)
                    ) / float(len(cat_logits))
                    loss = loss + cat_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1
            scheduler.step()
            last_loss = epoch_loss / max(n_batches, 1)

        self.fit_time_sec_ = float(time.perf_counter() - t0)
        self.last_loss_ = float(last_loss)
        self.peak_vram_mb_ = (
            float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            if use_cuda_stats
            else None
        )
        return self

    @torch.no_grad()
    def sample(self, n: int) -> pd.DataFrame:
        self._check_fitted()
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}.")
        if n == 0:
            return pd.DataFrame(columns=self.columns_)

        device = self._device()
        self.model_.eval().to(device)
        if self._alphas_cumprod is None:
            self._init_schedule(device)
        assert self._betas is not None
        assert self._alphas is not None
        assert self._alphas_cumprod is not None
        assert self._alphas_cumprod_prev is not None
        assert self._posterior_var is not None

        num_chunks: list[np.ndarray] = []
        cat_chunks: list[np.ndarray] = []
        n_num = len(self.numeric_cols_)

        for start in range(0, int(n), self.sample_batch_size):
            b = min(self.sample_batch_size, int(n) - start)
            num_t = torch.randn((b, n_num), device=device) if n_num > 0 else torch.empty((b, 0), device=device)
            cat_t_idx = [
                torch.randint(0, k, (b,), device=device, dtype=torch.long)
                for k in self.cat_cardinalities_
            ]

            for step in range(self.num_timesteps - 1, -1, -1):
                t = torch.full((b,), step, device=device, dtype=torch.long)
                cat_oh = [
                    F.one_hot(cat_t_idx[j], num_classes=k).float()
                    for j, k in enumerate(self.cat_cardinalities_)
                ]
                x_in = torch.cat([num_t, *cat_oh], dim=1) if cat_oh else num_t
                num_pred, cat_logits = self.model_(x_in, t)

                # Reverse numeric Gaussian step (clamped x0 prediction for numerical stability).
                if n_num > 0:
                    a_bar = self._alphas_cumprod[step]
                    a_bar_prev = self._alphas_cumprod_prev[step]
                    a_t = self._alphas[step]
                    beta_t = self._betas[step]
                    x0_pred = (num_t - torch.sqrt(1.0 - a_bar) * num_pred) / torch.sqrt(a_bar).clamp(min=1e-6)
                    x0_pred = x0_pred.clamp(-5.0, 5.0)
                    coef1 = beta_t * torch.sqrt(a_bar_prev) / (1.0 - a_bar).clamp(min=1e-12)
                    coef2 = (1.0 - a_bar_prev) * torch.sqrt(a_t) / (1.0 - a_bar).clamp(min=1e-12)
                    mean = coef1 * x0_pred + coef2 * num_t
                    if step > 0:
                        noise = torch.randn_like(num_t)
                        num_t = mean + torch.sqrt(self._posterior_var[step]) * noise
                    else:
                        num_t = mean

                # Reverse categorical multinomial posterior step.
                if cat_logits:
                    a_t = self._alphas[step].expand(b)
                    a_bar_prev = self._alphas_cumprod_prev[step].expand(b)
                    new_cat_idx: list[torch.Tensor] = []
                    for j, (logits, k) in enumerate(zip(cat_logits, self.cat_cardinalities_)):
                        log_x0_hat = F.log_softmax(logits, dim=-1)
                        if step == 0:
                            new_cat_idx.append(_sample_gumbel_max(log_x0_hat))
                        else:
                            log_xt = torch.log(cat_oh[j].clamp(min=1e-12))
                            log_q_step = _cat_step_log(log_xt, a_t, k)
                            log_q_prev = _cat_q_log(log_x0_hat, a_bar_prev, k)
                            log_post = F.log_softmax(log_q_step + log_q_prev, dim=-1)
                            new_cat_idx.append(_sample_gumbel_max(log_post))
                    cat_t_idx = new_cat_idx

            if n_num > 0:
                num_chunks.append(num_t.cpu().numpy())
            if cat_t_idx:
                cat_chunks.append(torch.stack(cat_t_idx, dim=1).cpu().numpy())

        out_cols: dict[str, Any] = {}
        if n_num > 0 and self.qt_ is not None:
            num_norm = np.concatenate(num_chunks, axis=0)
            num_inv = self.qt_.inverse_transform(np.clip(num_norm, -5.0, 5.0))
            for j, col in enumerate(self.numeric_cols_):
                vals = num_inv[:, j]
                if col in self.active_log_cols_:
                    vals = np.clip(np.expm1(vals), 0.0, None)
                if self.enforce_min_max_values:
                    lo, hi = self.bounds_[col]
                    vals = np.clip(vals, lo, hi)
                if self.enforce_rounding and col in self.integer_cols_:
                    vals = np.rint(vals)
                out_cols[col] = vals

        if cat_chunks:
            cat_all = np.concatenate(cat_chunks, axis=0)
            for j, col in enumerate(self.categorical_cols_):
                cats = self.cat_categories_[col]
                out_cols[col] = [cats[int(idx)] for idx in cat_all[:, j]]

        synth = pd.DataFrame(out_cols)[self.columns_].copy().reset_index(drop=True)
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
        torch.save(self.model_.state_dict(), out_dir / "model.pt")
        if self.qt_ is not None:
            joblib.dump(self.qt_, out_dir / "quantile.joblib")
        meta = {
            "class": self.__class__.__name__,
            "num_timesteps": self.num_timesteps,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "time_dim": self.time_dim,
            "enable_gpu": self.enable_gpu,
            "log_transform_cols": list(self.log_transform_cols),
            "active_log_cols": list(self.active_log_cols_),
            "enforce_min_max_values": self.enforce_min_max_values,
            "enforce_rounding": self.enforce_rounding,
            "sample_batch_size": self.sample_batch_size,
            "columns": self.columns_,
            "dtypes": self.dtypes_,
            "numeric_cols": self.numeric_cols_,
            "categorical_cols": self.categorical_cols_,
            "cat_categories": self.cat_categories_,
            "cat_cardinalities": self.cat_cardinalities_,
            "integer_cols": self.integer_cols_,
            "bounds": {k: list(v) for k, v in self.bounds_.items()},
            "seed": self.seed_,
            "fit_time_sec": self.fit_time_sec_,
            "peak_vram_mb": self.peak_vram_mb_,
            "last_loss": self.last_loss_,
        }
        (out_dir / "wrapper_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out_dir

    @classmethod
    def load(cls, path: str | Path) -> "TabDDPMGenerator":
        in_dir = Path(path)
        meta = json.loads((in_dir / "wrapper_meta.json").read_text(encoding="utf-8"))
        gen = cls(
            num_timesteps=meta["num_timesteps"],
            epochs=meta["epochs"],
            batch_size=meta["batch_size"],
            lr=meta["lr"],
            weight_decay=meta["weight_decay"],
            hidden_dims=tuple(meta["hidden_dims"]),
            dropout=meta["dropout"],
            time_dim=meta["time_dim"],
            enable_gpu=meta["enable_gpu"],
            log_transform_cols=tuple(meta["log_transform_cols"]),
            enforce_min_max_values=meta["enforce_min_max_values"],
            enforce_rounding=meta["enforce_rounding"],
            sample_batch_size=meta["sample_batch_size"],
        )
        gen.columns_ = list(meta["columns"])
        gen.dtypes_ = dict(meta["dtypes"])
        gen.numeric_cols_ = list(meta["numeric_cols"])
        gen.categorical_cols_ = list(meta["categorical_cols"])
        gen.cat_categories_ = {k: list(v) for k, v in meta["cat_categories"].items()}
        gen.cat_cardinalities_ = list(meta["cat_cardinalities"])
        gen.active_log_cols_ = list(meta["active_log_cols"])
        gen.integer_cols_ = list(meta["integer_cols"])
        gen.bounds_ = {k: (float(v[0]), float(v[1])) for k, v in meta["bounds"].items()}
        gen.seed_ = meta["seed"]
        gen.fit_time_sec_ = float(meta["fit_time_sec"])
        gen.peak_vram_mb_ = meta["peak_vram_mb"]
        gen.last_loss_ = meta["last_loss"]

        qt_path = in_dir / "quantile.joblib"
        gen.qt_ = joblib.load(qt_path) if qt_path.exists() else None

        device = gen._device()
        gen._init_schedule(device)
        gen.model_ = _TabDDPMMLP(
            n_num=len(gen.numeric_cols_),
            cat_cardinalities=gen.cat_cardinalities_,
            hidden_dims=gen.hidden_dims,
            time_dim=gen.time_dim,
            dropout=gen.dropout,
        ).to(device)
        state = torch.load(in_dir / "model.pt", map_location=device, weights_only=True)
        gen.model_.load_state_dict(state)
        gen.model_.eval()
        return gen
