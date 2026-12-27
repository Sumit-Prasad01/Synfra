"""Section C: Generate raw PR curves, calibration curves, DCR density overlays, and MIA ROC curves (seed=42).

Reuses the exact best hyperparameters already tuned in V1/V2 (zero Optuna re-tuning!) so all
XGBoost GPU refits take ~1-2 min total. Runs Option A 85/15 privacy models (seed=42) to save
un-leaked raw member vs in-time vs later-period distance arrays for DCR density & MIA ROC plots.

Outputs:
  data/synthetic/curves_seed42/*.npz (cached arrays)
  reports/figures/11_dcr_distance_distributions.png
  reports/figures/15_pr_and_calibration_curves.png
  reports/figures/16_mia_roc_curves.png

Usage:
    python scripts/generate_curves.py
"""

from __future__ import annotations

import ast
import glob
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CTGAN_BATCH_SIZE,
    CTGAN_EPOCHS,
    CTGAN_PAC,
    PROCESSED_DIR,
    SCHEMA_PATH,
    SYNTHETIC_DIR,
    TABDDPM_BATCH_SIZE,
    TABDDPM_EPOCHS,
    TABDDPM_STEPS,
    TARGET_COL,
    TVAE_BATCH_SIZE,
    TVAE_EPOCHS,
)
from src.evaluation.privacy import _encode, _nearest, split_in_time_control
from src.evaluation.utility import assemble_tstr_train, encode_readable_features
from src.models.classical import prepare_classical_train
from src.models.classifiers import get_feature_columns, prepare_xgb_frame
from src.models.generators.sdv_models import (
    CTGANGenerator,
    TVAEGenerator,
    extract_fraud_train_features,
)
from src.models.generators.tabddpm import TabDDPMGenerator
from utils.logger import get_logger

logger = get_logger(__name__)

V1_DIR = SYNTHETIC_DIR / "benchmark_v1"
V2_DIR = SYNTHETIC_DIR / "benchmark_v2"
CACHE_DIR = SYNTHETIC_DIR / "curves_seed42"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

PALETTE = {
    "none": "#4A5568",
    "class_weights": "#A0AEC0",
    "smotenc": "#009E73",
    "smotenc_0.5x": "#009E73",
    "ctgan_1x": "#D55E00",
    "tvae_1x": "#CC79A7",
    "tabddpm_1x": "#0072B2",
    "tabddpm_tstr": "#56B4E9",
    "ctgan": "#D55E00",
    "tvae": "#CC79A7",
    "tabddpm": "#0072B2",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E0",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _fit_xgb_probs(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    cat_cols: list[str],
    schema: dict,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    feat = list(X_tr.columns)
    dtr = xgb.DMatrix(prepare_xgb_frame(X_tr, feat, cat_cols, schema), label=y_tr, enable_categorical=True)
    dva = xgb.DMatrix(prepare_xgb_frame(X_va, feat, cat_cols, schema), label=y_va, enable_categorical=True)
    dte = xgb.DMatrix(prepare_xgb_frame(X_te, feat, cat_cols, schema), label=y_te, enable_categorical=True)
    bst = xgb.train(
        params=params,
        dtrain=dtr,
        num_boost_round=2000,
        evals=[(dva, "val")],
        early_stopping_rounds=50,
        verbose_eval=False,
    )
    end = int(bst.best_iteration) + 1
    return bst.predict(dva, iteration_range=(0, end)), bst.predict(dte, iteration_range=(0, end))


def compute_pr_and_calibration_cache(schema: dict) -> dict[str, dict[str, np.ndarray]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = CACHE_DIR / "test_probs_seed42.npz"
    tr_enc = pd.read_parquet(PROCESSED_DIR / "train_encoded.parquet")
    va_enc = pd.read_parquet(PROCESSED_DIR / "val_encoded.parquet")
    te_enc = pd.read_parquet(PROCESSED_DIR / "test_encoded.parquet")
    feat = get_feature_columns(tr_enc)
    cat_cols = schema["meta"]["categorical_features"]
    cols_schema = schema["columns"]
    y_tr = tr_enc[TARGET_COL].to_numpy("int8")
    y_va = va_enc[TARGET_COL].to_numpy("int8")
    y_te = te_enc[TARGET_COL].to_numpy("int8")

    if npz_path.exists():
        logger.info("Loading cached test probabilities from %s", npz_path)
        data = np.load(npz_path)
        return {"y_test": y_te, "probs": {k: data[k] for k in data.files}}

    v1_df = pd.read_csv(V1_DIR / "benchmark_v1_cells.csv")
    base_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "learning_rate": 0.03,
        "max_depth": 10,
        "min_child_weight": 2.5,
        "subsample": 0.8,
        "colsample_bytree": 0.75,
        "seed": 42,
        "verbosity": 0,
    }

    def _v1_params(cell_key: str) -> dict:
        row = v1_df[(v1_df["cell_key"] == cell_key) & (v1_df["seed"] == 42)].iloc[0]
        p = ast.literal_eval(row["best_params"])
        p["device"] = "cuda" if torch.cuda.is_available() else "cpu"
        return p

    tr_fraud = tr_enc[tr_enc[TARGET_COL] == 1]
    n_fraud = len(tr_fraud)
    ctgan_pool = pd.read_parquet(sorted(glob.glob(str(V1_DIR / "cache" / "ctgan_pool_seed42_ba465b6e4e.parquet")))[0])
    tvae_pool = pd.read_parquet(sorted(glob.glob(str(V2_DIR / "cache" / "tvae_fraud_pool_seed42_*.parquet")))[0])
    ddpm_pool = pd.read_parquet(sorted(glob.glob(str(V2_DIR / "cache" / "tabddpm_fraud_pool_seed42_*.parquet")))[0])
    ddpm_legit = pd.read_parquet(sorted(glob.glob(str(V2_DIR / "cache" / "tabddpm_legit_pool_seed42_*.parquet")))[0])

    jobs = []
    # none
    jobs.append(("none", tr_enc[feat], y_tr, _v1_params("none")))
    # class_weights
    X_cw, y_cw, spw = prepare_classical_train("class_weights", tr_enc[feat], y_tr, seed=42)
    jobs.append(("class_weights", X_cw, y_cw, _v1_params("class_weights")))
    # smotenc_0.5x
    X_sm, y_sm, _ = prepare_classical_train("smotenc", tr_enc[feat], y_tr, seed=42, ratio=0.5, categorical_features=cat_cols)
    jobs.append(("smotenc_0.5x", X_sm, y_sm, _v1_params("smotenc_0.5x")))
    # ctgan_1x
    ct_e = encode_readable_features(ctgan_pool.iloc[:n_fraud], cols_schema, feat, cat_cols)
    jobs.append(("ctgan_1x", pd.concat([tr_enc[feat], ct_e], ignore_index=True), np.concatenate([y_tr, np.ones(n_fraud, dtype="int8")]), _v1_params("ctgan_1x")))
    # tvae_1x
    tv_e = encode_readable_features(tvae_pool.iloc[:n_fraud], cols_schema, feat, cat_cols)
    jobs.append(("tvae_1x", pd.concat([tr_enc[feat], tv_e], ignore_index=True), np.concatenate([y_tr, np.ones(n_fraud, dtype="int8")]), dict(base_params)))
    # tabddpm_1x
    dd_e = encode_readable_features(ddpm_pool.iloc[:n_fraud], cols_schema, feat, cat_cols)
    jobs.append(("tabddpm_1x", pd.concat([tr_enc[feat], dd_e], ignore_index=True), np.concatenate([y_tr, np.ones(n_fraud, dtype="int8")]), dict(base_params)))
    # tabddpm_tstr
    X_ts, y_ts = assemble_tstr_train(ddpm_legit, ddpm_pool, schema, feat, cat_cols, float(y_tr.mean()), seed=42)
    jobs.append(("tabddpm_tstr", X_ts, y_ts, dict(base_params)))

    probs = {}
    for name, Xtr, ytr, p in jobs:
        t0 = time.perf_counter()
        _, p_te = _fit_xgb_probs(Xtr, ytr, va_enc[feat], y_va, te_enc[feat], y_te, cat_cols, schema, p)
        probs[name] = p_te.astype("float32")
        logger.info("PR/Calib refit %-14s time=%.1fs test_pr_auc=%.4f", name, time.perf_counter() - t0, average_precision_score(y_te, p_te))

    np.savez_compressed(npz_path, **probs)
    return {"y_test": y_te, "probs": probs}


def compute_raw_privacy_distances(schema: dict, seed: int = 42, n_synth: int = 2000) -> dict[str, dict[str, np.ndarray]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    fraud_all = extract_fraud_train_features(tr)
    later = pd.concat([extract_fraud_train_features(va), extract_fraud_train_features(te)], ignore_index=True)
    members, in_time = split_in_time_control(fraud_all, holdout_frac=0.15, seed=seed)
    num_cols = schema["meta"]["numeric_features"]
    cat_cols = schema["meta"]["categorical_features"]
    use_gpu = torch.cuda.is_available()

    builders = {
        "tabddpm": lambda: TabDDPMGenerator(num_timesteps=TABDDPM_STEPS, epochs=TABDDPM_EPOCHS, batch_size=TABDDPM_BATCH_SIZE, enable_gpu=use_gpu),
        "ctgan": lambda: CTGANGenerator(epochs=CTGAN_EPOCHS, batch_size=CTGAN_BATCH_SIZE, pac=CTGAN_PAC, enable_gpu=use_gpu),
        "tvae": lambda: TVAEGenerator(epochs=TVAE_EPOCHS, batch_size=TVAE_BATCH_SIZE, enable_gpu=use_gpu),
    }

    for g_name, factory in builders.items():
        npz_path = CACHE_DIR / f"raw_priv_dists_{g_name}_seed{seed}.npz"
        if npz_path.exists():
            logger.info("Loading cached raw privacy distances for %s", g_name)
            d = np.load(npz_path)
            out[g_name] = {k: d[k] for k in d.files}
            continue

        logger.info("Fitting Option A %s (seed=%d, members=%d) for DCR density & MIA ROC...", g_name, seed, len(members))
        gen = factory()
        gen.fit(members, schema, seed=seed)
        synth = gen.sample(n_synth)
        logger.info("%s fit done in %.1fs; computing raw Gower distances...", g_name, gen.fit_time_sec_)

        # DCR distances (synth -> equal-sized refs scaled on members)
        s_d, m_d, it_d, lt_d = _encode([synth, members, in_time, later], members, num_cols, cat_cols)
        rng = np.random.default_rng(seed)
        mi = rng.choice(len(members), size=len(in_time), replace=False)
        li = rng.choice(len(later), size=len(in_time), replace=False)
        dcr_mem = _nearest(s_d, (m_d[0][mi], m_d[1][mi]))
        dcr_in_time = _nearest(s_d, it_d)
        dcr_later = _nearest(s_d, (lt_d[0][li], lt_d[1][li]))

        # MIA distances (real candidate -> synth scaled strictly on synth)
        s_m, mem_m, it_m, lt_m = _encode([synth, members, in_time, later], synth, num_cols, cat_cols)
        mia_d_mem = _nearest(mem_m, s_m)
        mia_d_in_time = _nearest(it_m, s_m)
        mia_d_later = _nearest(lt_m, s_m)

        arrays = {
            "dcr_mem": dcr_mem,
            "dcr_in_time": dcr_in_time,
            "dcr_later": dcr_later,
            "mia_d_mem": mia_d_mem,
            "mia_d_in_time": mia_d_in_time,
            "mia_d_later": mia_d_later,
        }
        np.savez_compressed(npz_path, **arrays)
        out[g_name] = arrays
    return out


def fig_15_pr_and_calibration(bundle: dict, dpi: int = 200) -> Path:
    y_te = bundle["y_test"]
    probs = bundle["probs"]
    order = ["smotenc_0.5x", "none", "tabddpm_1x", "tvae_1x", "ctgan_1x", "class_weights", "tabddpm_tstr"]
    labels = {
        "none": "none",
        "class_weights": "class_weights",
        "smotenc_0.5x": "SMOTENC 0.5x",
        "ctgan_1x": "CTGAN 1x",
        "tvae_1x": "TVAE 1x",
        "tabddpm_1x": "TabDDPM 1x",
        "tabddpm_tstr": "TabDDPM TSTR",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    for k in order:
        if k not in probs:
            continue
        p = probs[k]
        ap = average_precision_score(y_te, p)
        prec, rec, _ = precision_recall_curve(y_te, p)
        ls = "--" if k == "tabddpm_tstr" else "-"
        lw = 2.1 if k in ("smotenc_0.5x", "none", "tabddpm_tstr") else 1.5
        ax1.plot(rec, prec, color=PALETTE[k], linestyle=ls, linewidth=lw, label=f"{labels[k]} (AP={ap:.3f})")

        # Reliability curve (10 quantile bins)
        frac_pos, mean_pred = calibration_curve(y_te, np.clip(p, 0, 1), n_bins=10, strategy="quantile")
        ax2.plot(mean_pred, frac_pos, color=PALETTE[k], linestyle=ls, marker="o", markersize=4, linewidth=lw, label=labels[k])

    ax1.axhline(y_te.mean(), color="#CBD5E0", linestyle=":", linewidth=1.1, label=f"No-skill ({y_te.mean():.3f})")
    ax1.set_xlabel("Recall on Test")
    ax1.set_ylabel("Precision on Test")
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)
    ax1.set_title("Precision–Recall Curves (Untouched Test, seed=42)")
    ax1.legend(fontsize=8.2, loc="upper right")

    ax2.plot([0, 1], [0, 1], color="#2D3748", linestyle="--", linewidth=1.1, label="Perfect calibration")
    ax2.set_xlabel("Mean Predicted Probability")
    ax2.set_ylabel("Observed Fraud Fraction")
    ax2.set_xlim(0, 0.9)
    ax2.set_ylim(0, 0.9)
    ax2.set_title("Calibration Curves (10 Quantile Bins, seed=42)")
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.suptitle("Single-Seed (42) Test Curves: Discrimination & Probability Calibration", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "15_pr_and_calibration_curves.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    logger.info("Saved figure -> %s", out)
    return out


def fig_11_dcr_density(dists: dict[str, dict[str, np.ndarray]], dpi: int = 200) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    for ax, g in zip(axes, ("ctgan", "tvae", "tabddpm")):
        d = dists[g]
        bins = np.linspace(0.0, 0.16, 40)
        ax.hist(d["dcr_mem"], bins=bins, density=True, alpha=0.45, color=PALETTE["tabddpm"], label=f"Members (p5={np.percentile(d['dcr_mem'], 5):.3f})")
        ax.hist(d["dcr_in_time"], bins=bins, density=True, alpha=0.45, color=PALETTE["smotenc"], label=f"In-time ctrl (p5={np.percentile(d['dcr_in_time'], 5):.3f})")
        ax.hist(d["dcr_later"], bins=bins, density=True, histtype="step", linewidth=2.0, color=PALETTE["ctgan"], label=f"Later ctrl (p5={np.percentile(d['dcr_later'], 5):.3f})")
        ax.set_xlabel("Gower Distance to Nearest Reference")
        ax.set_title(f"{g.upper()} (seed=42, Option A)")
        ax.legend(fontsize=7.8, loc="upper right")
    axes[0].set_ylabel("Density")
    fig.suptitle("Raw DCR Distance Distributions: Checking the Left Tail for Memorization", fontsize=13, fontweight="bold", y=1.03)
    fig.text(0.01, -0.04, "Tight overlap between Members and In-time Control indicates no excess near-copying in this distance test (not a guarantee of privacy).", fontsize=8.0, color="#4A5568")
    fig.tight_layout()
    out = FIG_DIR / "11_dcr_distance_distributions.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    logger.info("Saved figure -> %s", out)
    return out


def fig_16_mia_roc_curves(dists: dict[str, dict[str, np.ndarray]], seed: int = 42, dpi: int = 200) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    rng = np.random.default_rng(seed)

    for g in ("ctgan", "tvae", "tabddpm"):
        d = dists[g]
        dm, di, dl = d["mia_d_mem"], d["mia_d_in_time"], d["mia_d_later"]
        n_bal = min(len(dm), len(di), len(dl))
        mi = rng.choice(len(dm), size=n_bal, replace=False)
        ii = rng.choice(len(di), size=n_bal, replace=False)
        li = rng.choice(len(dl), size=n_bal, replace=False)

        y = np.concatenate([np.ones(n_bal, dtype="int8"), np.zeros(n_bal, dtype="int8")])
        s_in = np.concatenate([-dm[mi], -di[ii]])
        s_lt = np.concatenate([-dm[mi], -dl[li]])

        fpr_in, tpr_in, _ = roc_curve(y, s_in)
        auc_in = roc_auc_score(y, s_in)
        fpr_lt, tpr_lt, _ = roc_curve(y, s_lt)
        auc_lt = roc_auc_score(y, s_lt)

        ax1.plot(fpr_in, tpr_in, color=PALETTE[g], linewidth=2.0, label=f"{g.upper()} in-time (AUC={auc_in:.3f})")
        ax1.plot(fpr_lt, tpr_lt, color=PALETTE[g], linewidth=1.3, linestyle="--", alpha=0.75, label=f"{g.upper()} later (AUC={auc_lt:.3f})")

        ax2.plot(fpr_in, tpr_in, color=PALETTE[g], linewidth=2.0, label=f"{g.upper()} in-time")
        ax2.plot(fpr_lt, tpr_lt, color=PALETTE[g], linewidth=1.3, linestyle="--", alpha=0.75)

    for ax in (ax1, ax2):
        ax.plot([0, 1], [0, 1], color="#2D3748", linestyle=":", linewidth=1.2, label="Random guess" if ax is ax1 else None)

    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("Full Distance-Based MIA ROC Curves (seed=42)")
    ax1.legend(fontsize=8.0, loc="lower right")

    ax2.set_xlim(0.0, 0.15)
    ax2.set_ylim(0.0, 0.25)
    ax2.set_xlabel("False Positive Rate (FPR ≤ 0.15)")
    ax2.set_ylabel("True Positive Rate (TPR)")
    ax2.set_title("Low-FPR Zoom (Targeted Leakage Check)")
    ax2.legend(fontsize=8.2, loc="upper left")

    fig.suptitle("Black-Box Distance-Based MIA ROC Curves (Option A 85/15 Split)", fontsize=13, fontweight="bold", y=1.02)
    fig.text(0.01, -0.04, "AUC near 0.50 and curve near the diagonal mean this specific distance-based attack did no better than random guessing. It is not a guarantee of privacy.", fontsize=8.0, color="#4A5568")
    fig.tight_layout()
    out = FIG_DIR / "16_mia_roc_curves.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    logger.info("Saved figure -> %s", out)
    return out


def main() -> None:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    bundle = compute_pr_and_calibration_cache(schema)
    fig_15_pr_and_calibration(bundle)

    dists = compute_raw_privacy_distances(schema, seed=42, n_synth=2000)
    fig_11_dcr_density(dists)
    fig_16_mia_roc_curves(dists)
    logger.info("Section C curves complete (Figures 11, 15, 16).")


if __name__ == "__main__":
    main()
