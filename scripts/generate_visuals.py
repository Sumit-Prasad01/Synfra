"""Generate publication-quality figures for all V1 and V2 benchmark results.

Outputs 8 high-DPI PNG figures to ``reports/figures/`` (configurable via ``--output-dir``):
  01_augmentation_pr_auc.png               - V1 + V2 test PR-AUC (mean +/- std)
  02_val_test_gap_and_lift.png             - Temporal val->test gap & paired lift vs none
  03_recall_precision_tradeoff.png         - Val-calibrated P50/P80 drift (recall vs test precision)
  04_fidelity_vs_drift_floor.png           - Phase 2.2 fidelity metrics anchored to drift floor
  05_fidelity_categorical_and_outliers.png - Per-column TVD & heavy-tail Wasserstein diagnosis
  06_tstr_vs_trtr.png                      - Phase 2.3 TSTR replacement utility & compute efficiency
  07_privacy_dcr_and_mia.png               - Phase 2.4 DCR (with SMOTENC control) & distance MIA
  08_amt_ecdf_and_corr_error.png           - Real vs synthetic TransactionAmt ECDF & corr error maps

Usage:
    python scripts/generate_visuals.py
    python scripts/generate_visuals.py --output-dir reports/figures --dpi 200
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DIR, SCHEMA_PATH, SYNTHETIC_DIR
from utils.logger import get_logger

logger = get_logger(__name__)

V1_DIR = SYNTHETIC_DIR / "benchmark_v1"
V2_DIR = SYNTHETIC_DIR / "benchmark_v2"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "figures"

# Colorblind-safe Okabe-Ito-inspired palette
PALETTE = {
    "none": "#4A5568",          # Slate gray
    "class_weights": "#A0AEC0", # Light gray
    "smotenc": "#009E73",       # Teal green
    "ctgan": "#D55E00",         # Vermilion
    "tvae": "#CC79A7",          # Muted purple
    "tabddpm": "#0072B2",       # Strong blue
    "floor": "#2D3748",         # Charcoal
    "later": "#E69F00",         # Amber
}

# Verified V1 SMOTENC positive-control DCR from Phase 1.4 diagnostic (seed=42, n_synth=1000)
SMOTENC_POS_CTRL_DCR = {"in_time": 0.5988, "later": 0.8640, "exact": 0.0030}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _method_color(cell_key: str) -> str:
    if cell_key == "none":
        return PALETTE["none"]
    if cell_key == "class_weights":
        return PALETTE["class_weights"]
    for prefix in ("smotenc", "ctgan", "tvae", "tabddpm"):
        if cell_key.startswith(prefix):
            return PALETTE[prefix]
    return "#718096"


def _save(fig: plt.Figure, out_dir: Path, filename: str, dpi: int) -> Path:
    path = out_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    logger.info("Saved figure -> %s", path)
    return path


def _load_combined_aug() -> pd.DataFrame:
    v1_cells = pd.read_csv(V1_DIR / "benchmark_v1_cells.csv")
    v2_cells = pd.read_csv(V2_DIR / "v2_augmentation_cells.csv")

    v1_keep = v1_cells[v1_cells["method"].isin(["none", "class_weights", "smotenc"])].copy()
    v1_keep["family"] = v1_keep["method"]
    v2_keep = v2_cells.copy()
    v2_keep["family"] = v2_keep["generator"]
    v2_keep["method"] = v2_keep["generator"]

    cols = [
        "cell_key", "family", "method", "ratio", "seed",
        "val_pr_auc", "pr_auc", "pr_auc_lift_vs_none",
        "f1", "recall_at_p50", "test_precision_p50",
        "recall_at_p80", "test_precision_p80",
    ]
    return pd.concat([v1_keep[cols], v2_keep[cols]], ignore_index=True)


def fig_01_augmentation_pr_auc(df: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    order = [
        "smotenc_0.5x", "smotenc_1x", "smotenc_2x",
        "none",
        "tvae_0.5x", "tabddpm_0.5x", "tabddpm_1x", "tvae_1x",
        "ctgan_0.5x", "tabddpm_2x", "class_weights",
        "ctgan_1x", "tvae_2x", "ctgan_2x",
    ]
    agg = df.groupby("cell_key")["pr_auc"].agg(["mean", lambda s: s.std(ddof=1)]).rename(
        columns={"<lambda_0>": "std"}
    )
    order = [k for k in order if k in agg.index]
    agg = agg.loc[order].iloc[::-1]  # best at top

    none_mean = float(agg.loc["none", "mean"])
    colors = [_method_color(k) for k in agg.index]

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    y = np.arange(len(agg))
    bars = ax.barh(
        y, agg["mean"], xerr=agg["std"], height=0.68,
        color=colors, edgecolor="white", linewidth=0.6,
        error_kw={"ecolor": "#1A202C", "elinewidth": 1.1, "capsize": 3},
    )
    ax.axvline(none_mean, color=PALETTE["none"], linestyle="--", linewidth=1.3, label=f"Raw train baseline (none: {none_mean:.4f})")

    for idx, (ck, row) in enumerate(agg.iterrows()):
        delta = row["mean"] - none_mean
        lbl = f"{row['mean']:.4f} ± {row['std']:.4f}"
        if ck != "none":
            lbl += f"  ({delta:+.4f})"
        ax.text(row["mean"] + row["std"] + 0.0012, idx, lbl, va="center", ha="left", fontsize=8.8, color="#1A202C")

    ax.set_yticks(y)
    ax.set_yticklabels(agg.index, fontsize=9.8)
    ax.set_xlim(0.43, 0.525)
    ax.set_xlabel("Test PR-AUC (untouched chronological test set, 118,108 rows)")
    ax.set_title("Augmentation Utility Benchmark (V1 + V2): Test PR-AUC (mean ± std, n=3 seeds)")
    ax.legend(loc="lower right", fontsize=9)
    fig.text(
        0.01, -0.02,
        "Note: XGBoost GPU (25 Optuna trials/cell on real val). With 3 seeds on a single test period, small differences within seed spread are inconclusive.",
        fontsize=8.2, color="#4A5568",
    )
    return _save(fig, out_dir, "01_augmentation_pr_auc.png", dpi)


def fig_02_val_test_gap_and_lift(df: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    order = [
        "smotenc_0.5x", "smotenc_1x", "smotenc_2x",
        "none", "class_weights",
        "tabddpm_0.5x", "tabddpm_1x", "tabddpm_2x",
        "tvae_0.5x", "tvae_1x", "tvae_2x",
        "ctgan_0.5x", "ctgan_1x", "ctgan_2x",
    ]
    agg = df.groupby("cell_key").agg(
        val_mean=("val_pr_auc", "mean"),
        test_mean=("pr_auc", "mean"),
        lift_mean=("pr_auc_lift_vs_none", "mean"),
        lift_std=("pr_auc_lift_vs_none", lambda s: s.std(ddof=1)),
    )
    order = [k for k in order if k in agg.index]
    agg = agg.loc[order].iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(agg))

    # Left panel: val -> test dumbbell gap
    for i, (ck, row) in enumerate(agg.iterrows()):
        gap = row["val_mean"] - row["test_mean"]
        c = _method_color(ck)
        ax1.plot([row["test_mean"], row["val_mean"]], [i, i], color=c, linewidth=2.2, alpha=0.8)
        ax1.scatter(row["test_mean"], i, color=c, s=55, zorder=4, label="Test PR-AUC" if i == 0 else None)
        ax1.scatter(row["val_mean"], i, color="white", edgecolor=c, linewidth=1.8, s=55, zorder=4, label="Val AP" if i == 0 else None)
        ax1.text(row["val_mean"] + 0.003, i, f"Δ={gap:.3f}", va="center", fontsize=8.0, color="#2D3748")

    ax1.set_yticks(y)
    ax1.set_yticklabels(agg.index, fontsize=9.5)
    ax1.set_xlim(0.45, 0.655)
    ax1.set_xlabel("Average Precision / PR-AUC")
    ax1.set_title("Temporal Generalization Gap (Val AP → Test PR-AUC)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.8)

    # Right panel: paired lift vs none with per-seed dots
    ax2.axvline(0.0, color="#2D3748", linestyle="--", linewidth=1.1)
    for i, (ck, row) in enumerate(agg.iterrows()):
        c = _method_color(ck)
        sub = df[df["cell_key"] == ck]["pr_auc_lift_vs_none"].to_numpy()
        if ck != "none":
            ax2.barh(
                i, row["lift_mean"], xerr=row["lift_std"], height=0.55,
                color=c, alpha=0.45, edgecolor=c, linewidth=0.9,
                error_kw={"ecolor": "#1A202C", "elinewidth": 1.0, "capsize": 2.5},
            )
            ax2.scatter(sub, np.full_like(sub, i) + np.linspace(-0.12, 0.12, len(sub)), color=c, s=26, zorder=5, edgecolor="white", linewidth=0.4)
        ax2.text(
            0.0225 if row["lift_mean"] >= 0 else -0.050, i,
            f"{row['lift_mean']:+.4f}" if ck != "none" else "ref",
            va="center", ha="left",
            fontsize=8.0, color="#2D3748",
        )
    ax2.set_xlim(-0.053, 0.036)
    ax2.set_xlabel("Paired PR-AUC Lift vs. none (per-seed dots + mean ± std)")
    ax2.set_title("Paired Lift Over Raw Training (none)")

    fig.suptitle("Why CTGAN Trails & SMOTENC Leads on Temporal Evaluation", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, "02_val_test_gap_and_lift.png", dpi)


def fig_03_recall_precision_tradeoff(df: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))
    configs = [
        ("p50", "recall_at_p50", "test_precision_p50", 0.50, "Val-Calibrated P50 Operating Point"),
        ("p80", "recall_at_p80", "test_precision_p80", 0.80, "Val-Calibrated P80 Operating Point"),
    ]
    markers = {"0.5": "o", "1.0": "s", "2.0": "^"}

    for ax, (_, r_col, p_col, target, title) in zip(axes, configs):
        ax.axvline(target, color="#E53E3E", linestyle="--", linewidth=1.3, label=f"Val target precision ({target:.0%})")
        agg = df.groupby(["cell_key", "family", "ratio"], dropna=False).agg(
            r_mean=(r_col, "mean"), r_std=(r_col, lambda s: s.std(ddof=1)),
            p_mean=(p_col, "mean"), p_std=(p_col, lambda s: s.std(ddof=1)),
        ).reset_index()

        seen_fam = set()
        for _, row in agg.iterrows():
            fam = row["family"]
            c = PALETTE[fam]
            mk = "D" if pd.isna(row["ratio"]) else markers.get(f"{row['ratio']:.1f}", "o")
            lbl = fam if fam not in seen_fam else None
            seen_fam.add(fam)
            ax.errorbar(
                row["p_mean"], row["r_mean"],
                xerr=row["p_std"], yerr=row["r_std"],
                fmt=mk, color=c, ecolor=c, elinewidth=1.0, capsize=2.5,
                markersize=7.5, markeredgecolor="white", markeredgewidth=0.6,
                label=lbl, zorder=4,
            )
            tag = row["cell_key"].replace("class_weights", "CW").replace("smotenc_", "SM ").replace("tabddpm_", "DDPM ").replace("ctgan_", "CG ").replace("tvae_", "TV ")
            if row["cell_key"] in ("none", "class_weights", "smotenc_0.5x", "smotenc_2x", "tabddpm_1x", "ctgan_2x", "tvae_0.5x"):
                dx, dy = (6, 6) if row["cell_key"] != "ctgan_2x" else (-28, -13)
                ax.annotate(tag, (row["p_mean"], row["r_mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#1A202C")

        ax.set_xlabel("Actual Achieved Precision on Test")
        ax.set_ylabel("Recall on Test")
        ax.set_title(title)
        ax.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)

    fig.suptitle("Operating Threshold Drift: Achieved Test Precision vs. Recall (mean ± std, n=3)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, "03_recall_precision_tradeoff.png", dpi)


def fig_04_fidelity_vs_drift_floor(out_dir: Path, dpi: int) -> Path:
    df = pd.read_csv(V2_DIR / "v2_fidelity.csv")
    metrics = [
        ("mean_ks", "floor_ks", "Mean KS\n(lower is closer)", (0, 0.23)),
        ("mean_w_norm", "floor_w_norm", "Mean Norm. Wasserstein\n(lower is closer)*", (0, 0.22)),
        ("mean_tvd", "floor_tvd", "Mean Category TVD\n(lower is closer)", (0, 0.24)),
        ("corr_mae", "floor_corr_mae", "Correlation MAE\n(lower is closer)", (0, 0.135)),
        ("c2st_auc", "floor_c2st_auc", "5-Fold C2ST ROC-AUC\n(closer to 0.50/floor)", (0.5, 1.05)),
    ]
    gens = ["ctgan", "tvae", "tabddpm"]

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 4.4))
    for ax, (m_col, f_col, title, ylim) in zip(axes, metrics):
        floor_val = float(df[f_col].mean())
        means = [float(df[df["generator"] == g][m_col].mean()) for g in gens]
        stds = [float(df[df["generator"] == g][m_col].std(ddof=1)) for g in gens]
        x = np.arange(len(gens) + 1)
        vals = [floor_val, *means]
        errs = [0.0, *stds]
        cols = [PALETTE["floor"], PALETTE["ctgan"], PALETTE["tvae"], PALETTE["tabddpm"]]
        labels = ["Drift\nFloor", "CTGAN", "TVAE", "TabDDPM"]

        bars = ax.bar(x, vals, yerr=errs, color=cols, width=0.65, edgecolor="white", error_kw={"ecolor": "#1A202C", "capsize": 3, "elinewidth": 1.0})
        ax.axhline(floor_val, color=PALETTE["floor"], linestyle="--", linewidth=1.0, alpha=0.7)
        for i, (v, e) in enumerate(zip(vals, errs)):
            ax.text(i, v + e + (ylim[1] - ylim[0]) * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if i == 3 else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.5)

    fig.suptitle("Phase 2.2 Statistical Fidelity vs. Real Temporal Drift Floor (mean ± std, n=3)", fontsize=13, fontweight="bold", y=1.04)
    fig.text(
        0.01, -0.04,
        "*TabDDPM's higher Mean Norm. Wasserstein is driven by heavy-tailed inversion outliers (notably V187: 1.149 vs floor 0.050); see Figure 05.",
        fontsize=8.2, color="#4A5568",
    )
    fig.tight_layout()
    return _save(fig, out_dir, "04_fidelity_vs_drift_floor.png", dpi)


def fig_05_fidelity_categorical_and_outliers(out_dir: Path, dpi: int) -> Path:
    fids = {}
    for g in ("ctgan", "tvae", "tabddpm"):
        p = sorted(glob.glob(str(V2_DIR / "cache" / f"{g}_fidelity_seed42_*.json")))[0]
        fids[g] = json.loads(Path(p).read_text(encoding="utf-8"))

    cat_cols = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: Categorical TVD per column
    x = np.arange(len(cat_cols))
    w = 0.2
    series_spec = [
        ("Drift Floor", fids["ctgan"]["drift_floor_train_vs_later"]["categorical_per_column"], PALETTE["floor"]),
        ("CTGAN", fids["ctgan"]["synth_vs_later"]["categorical_per_column"], PALETTE["ctgan"]),
        ("TVAE", fids["tvae"]["synth_vs_later"]["categorical_per_column"], PALETTE["tvae"]),
        ("TabDDPM", fids["tabddpm"]["synth_vs_later"]["categorical_per_column"], PALETTE["tabddpm"]),
    ]
    for idx, (lbl, dct, col) in enumerate(series_spec):
        ax1.bar(x + (idx - 1.5) * w, [dct[c] for c in cat_cols], width=w, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_cols, rotation=15, ha="right", fontsize=9.2)
    ax1.set_ylabel("Total Variation Distance (TVD)")
    ax1.set_title("Per-Column Categorical TVD (seed=42)")
    ax1.legend(fontsize=8.5)

    # Right: Worst numeric normalized Wasserstein columns across all 3 generators
    outlier_cols = ["V187", "card5", "card1", "V70", "V91", "D11", "card2", "TransactionAmt"]
    y = np.arange(len(outlier_cols))
    h = 0.2
    num_spec = [
        ("Drift Floor", fids["ctgan"]["drift_floor_train_vs_later"]["numeric_per_column"], PALETTE["floor"]),
        ("CTGAN", fids["ctgan"]["synth_vs_later"]["numeric_per_column"], PALETTE["ctgan"]),
        ("TVAE", fids["tvae"]["synth_vs_later"]["numeric_per_column"], PALETTE["tvae"]),
        ("TabDDPM", fids["tabddpm"]["synth_vs_later"]["numeric_per_column"], PALETTE["tabddpm"]),
    ]
    for idx, (lbl, dct, col) in enumerate(num_spec):
        vals = [dct[c]["wasserstein_norm"] for c in outlier_cols]
        ax2.barh(y + (idx - 1.5) * h, vals, height=h, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels(outlier_cols, fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Std-Normalized 1D Wasserstein Distance")
    ax2.set_title("Worst Numeric Wasserstein Outliers (seed=42)")
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Fidelity Deep Dive: High-Cardinality Categoricals & Tail Outliers", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, "05_fidelity_categorical_and_outliers.png", dpi)


def fig_06_tstr_vs_trtr(out_dir: Path, dpi: int) -> Path:
    tstr = pd.read_csv(V2_DIR / "v2_tstr.csv")
    gens = ["ctgan", "tvae", "tabddpm"]
    labels = ["CTGAN", "TVAE", "TabDDPM"]
    colors = [PALETTE[g] for g in gens]
    trtr_mean = float(tstr.drop_duplicates("seed")["trtr_pr_auc"].mean())

    # Load fraud fit times & VRAM
    fraud_times = {}
    fraud_vram = {}
    for g in gens:
        if g == "ctgan":
            paths = sorted(glob.glob(str(V1_DIR / "cache" / "ctgan_pool_seed*_ba465b6e4e.json")))
        else:
            paths = sorted(glob.glob(str(V2_DIR / "cache" / f"{g}_fraud_pool_*.json")))
        ds = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
        fraud_times[g] = np.mean([d["fit_time_sec"] for d in ds]) / 60.0
        fraud_vram[g] = np.mean([d["peak_vram_mb"] for d in ds])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # Left: TSTR PR-AUC + F1 vs TRTR
    x = np.arange(len(gens))
    w = 0.34
    pr_m = [tstr[tstr["generator"] == g]["pr_auc"].mean() for g in gens]
    pr_s = [tstr[tstr["generator"] == g]["pr_auc"].std(ddof=1) for g in gens]
    f1_m = [tstr[tstr["generator"] == g]["f1"].mean() for g in gens]
    f1_s = [tstr[tstr["generator"] == g]["f1"].std(ddof=1) for g in gens]

    ax1.bar(x - w / 2, pr_m, yerr=pr_s, width=w, color=colors, edgecolor="white", label="TSTR PR-AUC", error_kw={"ecolor": "#1A202C", "capsize": 3})
    ax1.bar(x + w / 2, f1_m, yerr=f1_s, width=w, color=colors, alpha=0.5, edgecolor=colors, linewidth=1.0, label="TSTR F1 (val thr)", error_kw={"ecolor": "#1A202C", "capsize": 3})
    for i, g in enumerate(gens):
        pts = tstr[tstr["generator"] == g]["pr_auc"].to_numpy()
        ax1.scatter(np.full_like(pts, i - w / 2) + np.linspace(-0.05, 0.05, len(pts)), pts, color="#1A202C", s=18, zorder=5, alpha=0.75)
        ratio_pct = 100.0 * tstr[tstr["generator"] == g]["tstr_to_trtr_ratio"].mean()
        ax1.text(i - w / 2, pr_m[i] + pr_s[i] + 0.015, f"{pr_m[i]:.3f}\n({ratio_pct:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.axhline(trtr_mean, color=PALETTE["none"], linestyle="--", linewidth=1.4, label=f"Full-354k TRTR ({trtr_mean:.4f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylim(0, 0.56)
    ax1.set_ylabel("Score on Untouched Real Test")
    ax1.set_title("Phase 2.3 TSTR Replacement Utility\n(50k synth legit + 1,751 synth fraud; real val)")
    ax1.legend(fontsize=8.3, loc="upper left")

    # Right: Training time (fraud 12k vs legit 50k) + VRAM badges
    legit_times = [tstr[tstr["generator"] == g]["legit_fit_sec"].mean() / 60.0 for g in gens]
    f_times = [fraud_times[g] for g in gens]

    ax2.bar(x - w / 2, f_times, width=w, color=colors, edgecolor="white", label="Fraud fit (11,988 rows)")
    ax2.bar(x + w / 2, legit_times, width=w, color=colors, alpha=0.55, edgecolor=colors, linewidth=1.0, label="Legit fit (50,000 rows)")
    for i, g in enumerate(gens):
        ax2.text(i - w / 2, f_times[i] + 0.6, f"{f_times[i]:.1f}m", ha="center", fontsize=8.5)
        ax2.text(i + w / 2, legit_times[i] + 0.6, f"{legit_times[i]:.1f}m", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i, -3.5, f"VRAM: {fraud_vram[g]:.0f} MB", ha="center", fontsize=7.8, color="#4A5568")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylim(0, 39)
    ax2.set_ylabel("Mean GPU Training Time per Seed (minutes)")
    ax2.set_title("Generator Compute Efficiency (RTX 3050 4 GB)")
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("TabDDPM Achieves 80.1% of Full-354k TRTR at 4.6×–6.5× Faster Training", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, "06_tstr_vs_trtr.png", dpi)


def fig_07_privacy_dcr_and_mia(out_dir: Path, dpi: int) -> Path:
    priv = pd.read_csv(V2_DIR / "v2_privacy.csv")
    gens = ["ctgan", "tvae", "tabddpm"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

    # Left: DCR share closer to members (with SMOTENC positive control)
    x = np.arange(len(gens) + 1)
    w = 0.34
    it_m = [priv[priv["generator"] == g]["dcr_in_time_share"].mean() for g in gens] + [SMOTENC_POS_CTRL_DCR["in_time"]]
    it_s = [priv[priv["generator"] == g]["dcr_in_time_share"].std(ddof=1) for g in gens] + [0.0]
    lt_m = [priv[priv["generator"] == g]["dcr_later_share"].mean() for g in gens] + [SMOTENC_POS_CTRL_DCR["later"]]
    lt_s = [priv[priv["generator"] == g]["dcr_later_share"].std(ddof=1) for g in gens] + [0.0]

    ax1.bar(x - w / 2, it_m, yerr=it_s, width=w, color=PALETTE["tabddpm"], edgecolor="white", label="In-time control (85/15 primary)", error_kw={"ecolor": "#1A202C", "capsize": 3})
    ax1.bar(x + w / 2, lt_m, yerr=lt_s, width=w, color=PALETTE["later"], edgecolor="white", label="Later-period control (val+test)", error_kw={"ecolor": "#1A202C", "capsize": 3})
    ax1.axhline(0.50, color="#2D3748", linestyle="--", linewidth=1.2, label="Random expectation (0.50)")
    ax1.axhline(0.60, color="#E53E3E", linestyle=":", linewidth=1.3, label="Heuristic flag (0.60)")
    for i in range(len(x)):
        ax1.text(i - w / 2, it_m[i] + it_s[i] + 0.015, f"{it_m[i]:.3f}", ha="center", fontsize=7.8)
        ax1.text(i + w / 2, lt_m[i] + lt_s[i] + 0.015, f"{lt_m[i]:.3f}", ha="center", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["CTGAN\n(exact=0)", "TVAE\n(exact=0)", "TabDDPM\n(exact=0)", "SMOTENC*\n(exact=0.003)"], fontsize=9.2)
    ax1.set_ylim(0.35, 0.96)
    ax1.set_ylabel("Share Closer to Training Members")
    ax1.set_title("Gower-Style DCR (Equal-Sized Reference Sets)")
    ax1.legend(fontsize=8.0, loc="upper left")

    # Right: Distance-based MIA ROC-AUC
    xg = np.arange(len(gens))
    mit_m = [priv[priv["generator"] == g]["mia_in_time_auc"].mean() for g in gens]
    mit_s = [priv[priv["generator"] == g]["mia_in_time_auc"].std(ddof=1) for g in gens]
    mlt_m = [priv[priv["generator"] == g]["mia_later_auc"].mean() for g in gens]
    mlt_s = [priv[priv["generator"] == g]["mia_later_auc"].std(ddof=1) for g in gens]

    ax2.bar(xg - w / 2, mit_m, yerr=mit_s, width=w, color=PALETTE["tabddpm"], edgecolor="white", label="In-time control (primary)", error_kw={"ecolor": "#1A202C", "capsize": 3})
    ax2.bar(xg + w / 2, mlt_m, yerr=mlt_s, width=w, color=PALETTE["later"], edgecolor="white", label="Later-period control (secondary)", error_kw={"ecolor": "#1A202C", "capsize": 3})
    ax2.axhline(0.50, color="#2D3748", linestyle="--", linewidth=1.2, label="Random guessing (0.50)")
    for i in range(len(xg)):
        ax2.text(i - w / 2, mit_m[i] + mit_s[i] + 0.006, f"{mit_m[i]:.4f}", ha="center", fontsize=8.0)
        ax2.text(i + w / 2, mlt_m[i] + mlt_s[i] + 0.006, f"{mlt_m[i]:.4f}", ha="center", fontsize=8.0)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(["CTGAN", "TVAE", "TabDDPM"], fontsize=10)
    ax2.set_ylim(0.45, 0.58)
    ax2.set_ylabel("MIA ROC-AUC")
    ax2.set_title("Black-Box Distance-Based MIA ROC-AUC")
    ax2.legend(fontsize=8.2, loc="upper left")

    fig.suptitle("Phase 2.4 Empirical Privacy Audit: DCR & Membership Inference Attack", fontsize=13, fontweight="bold", y=1.02)
    fig.text(
        0.01, -0.04,
        "AUC near 0.50 means this specific distance-based attack did no better than random guessing — not a guarantee of privacy or compliance. *SMOTENC is a single-seed (42) positive control.",
        fontsize=8.0, color="#4A5568",
    )
    fig.tight_layout()
    return _save(fig, out_dir, "07_privacy_dcr_and_mia.png", dpi)


def fig_08_amt_ecdf_and_corr_error(out_dir: Path, dpi: int) -> Path:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    num_cols = schema["meta"]["numeric_features"]

    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    real_tr = tr[tr["isFraud"] == 1].reset_index(drop=True)
    real_lt = pd.concat([va[va["isFraud"] == 1], te[te["isFraud"] == 1]], ignore_index=True)

    ctgan = pd.read_parquet(sorted(glob.glob(str(V1_DIR / "cache" / "ctgan_pool_seed42_ba465b6e4e.parquet")))[0])
    tvae = pd.read_parquet(sorted(glob.glob(str(V2_DIR / "cache" / "tvae_fraud_pool_seed42_*.parquet")))[0])
    ddpm = pd.read_parquet(sorted(glob.glob(str(V2_DIR / "cache" / "tabddpm_fraud_pool_seed42_*.parquet")))[0])

    fig = plt.figure(figsize=(14.5, 5.4))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.8, 1.0, 1.0, 1.0, 1.0], wspace=0.22)

    # Left: TransactionAmt log-scale ECDF
    ax_ecdf = fig.add_subplot(gs[0, 0])
    series_list = [
        ("Real Train Fraud", real_tr["TransactionAmt"], PALETTE["floor"], "-", 2.0),
        ("Real Later Fraud", real_lt["TransactionAmt"], PALETTE["later"], "--", 1.8),
        ("CTGAN", ctgan["TransactionAmt"], PALETTE["ctgan"], "-", 1.7),
        ("TVAE", tvae["TransactionAmt"], PALETTE["tvae"], "-", 1.7),
        ("TabDDPM", ddpm["TransactionAmt"], PALETTE["tabddpm"], "-", 1.9),
    ]
    for lbl, s, col, ls, lw in series_list:
        vals = np.sort(np.clip(s.to_numpy(dtype="float64"), 1e-2, None))
        ecdf_y = np.arange(1, len(vals) + 1) / len(vals)
        ax_ecdf.plot(vals, ecdf_y, label=lbl, color=col, linestyle=ls, linewidth=lw)
    ax_ecdf.set_xscale("log")
    ax_ecdf.set_xlim(1, 5000)
    ax_ecdf.set_xlabel("TransactionAmt ($, log scale)")
    ax_ecdf.set_ylabel("Cumulative Probability (ECDF)")
    ax_ecdf.set_title("TransactionAmt Distribution (seed=42)")
    ax_ecdf.legend(fontsize=8.2, loc="lower right")

    # Right 4 panels: |corr_later - corr_cand| heatmaps across key numeric features
    subset_cols = [
        "TransactionAmt", "card1", "card2", "addr1",
        "C1", "C5", "C9", "C13", "D1", "D4", "D15",
        "V258", "V294", "V201", "V70", "V283", "V91", "V308",
    ]
    subset_cols = [c for c in subset_cols if c in num_cols]
    ref_corr = real_lt[subset_cols].astype("float64").corr().fillna(0.0).to_numpy()
    full_ref_corr = real_lt[num_cols].astype("float64").corr().fillna(0.0).to_numpy()

    heat_specs = [
        ("Drift Floor\n(train vs later)", real_tr),
        ("CTGAN", ctgan),
        ("TVAE", tvae),
        ("TabDDPM", ddpm),
    ]
    im = None
    for idx, (title, frame) in enumerate(heat_specs):
        ax = fig.add_subplot(gs[0, idx + 1])
        cand_corr = frame[subset_cols].astype("float64").corr().fillna(0.0).to_numpy()
        diff = np.abs(ref_corr - cand_corr)
        full_cand = frame[num_cols].astype("float64").corr().fillna(0.0).to_numpy()
        frob = float(np.linalg.norm(full_ref_corr - full_cand, ord="fro"))
        im = ax.imshow(diff, vmin=0.0, vmax=0.45, cmap="magma_r", aspect="equal")
        ax.set_title(f"{title}\nFrob={frob:.2f}", fontsize=9.8)
        ax.set_xticks([])
        ax.set_yticks([])
        if idx == 0:
            ax.set_yticks(np.arange(len(subset_cols)))
            ax.set_yticklabels(subset_cols, fontsize=6.5)

    cbar = fig.colorbar(im, ax=fig.axes[1:], fraction=0.025, pad=0.02)
    cbar.set_label("|Corr(real later) − Corr(cand)|", fontsize=9)

    fig.suptitle("Distributional & Joint Correlation Fidelity vs. Real Later Fraud (seed=42)", fontsize=13, fontweight="bold", y=1.03)
    return _save(fig, out_dir, "08_amt_ecdf_and_corr_error.png", dpi)


def _write_gallery_md(out_dir: Path, saved: list[Path]) -> None:
    lines = [
        "# Benchmark Figures (V1 & V2)",
        "",
        "Generated automatically by `scripts/generate_visuals.py` from `data/synthetic/benchmark_v1/` and `data/synthetic/benchmark_v2/`.",
        "",
    ]
    titles = {
        "01_augmentation_pr_auc.png": "1. Augmentation Utility Overview (V1 + V2 Test PR-AUC)",
        "02_val_test_gap_and_lift.png": "2. Temporal Generalization Gap & Paired Lift vs `none`",
        "03_recall_precision_tradeoff.png": "3. Val-Calibrated Operating Threshold Drift (P50 & P80)",
        "04_fidelity_vs_drift_floor.png": "4. Statistical Fidelity vs Real Temporal Drift Floor",
        "05_fidelity_categorical_and_outliers.png": "5. Per-Column Categorical TVD & Heavy-Tail Wasserstein Outliers",
        "06_tstr_vs_trtr.png": "6. TSTR Replacement Utility & Generator Compute Efficiency",
        "07_privacy_dcr_and_mia.png": "7. Empirical Privacy Audit (DCR & Distance-Based MIA)",
        "08_amt_ecdf_and_corr_error.png": "8. `TransactionAmt` ECDF & Correlation-Matrix Error Heatmaps",
    }
    for p in saved:
        lines.append(f"## {titles.get(p.name, p.name)}")
        lines.append("")
        lines.append(f"![{p.name}]({p.name})")
        lines.append("")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate V1 & V2 benchmark visuals.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    _apply_style()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating V1 & V2 benchmark figures into %s (dpi=%d)...", out_dir, args.dpi)
    aug_df = _load_combined_aug()

    saved = [
        fig_01_augmentation_pr_auc(aug_df, out_dir, args.dpi),
        fig_02_val_test_gap_and_lift(aug_df, out_dir, args.dpi),
        fig_03_recall_precision_tradeoff(aug_df, out_dir, args.dpi),
        fig_04_fidelity_vs_drift_floor(out_dir, args.dpi),
        fig_05_fidelity_categorical_and_outliers(out_dir, args.dpi),
        fig_06_tstr_vs_trtr(out_dir, args.dpi),
        fig_07_privacy_dcr_and_mia(out_dir, args.dpi),
        fig_08_amt_ecdf_and_corr_error(out_dir, args.dpi),
    ]
    _write_gallery_md(out_dir, saved)
    logger.info("Generated %d figures + README.md in %s", len(saved), out_dir)


if __name__ == "__main__":
    main()
