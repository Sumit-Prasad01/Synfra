"""Generate extended V1+V2 visuals (Section A) and publication tables (Section B).

Outputs under ``reports/figures/``:
  09_dataset_timeline_and_drift.png   - Weekly volume & fraud rate across train/val/test
  10_full_50feature_ks_heatmap.png    - All 50 features (KS numeric / TVD categorical) heatmap
  12_pareto_utility_fidelity_speed.png- Pareto frontiers: TSTR vs Corr MAE & Aug vs DCR
  13_feature_missingness_and_gain.png - Top 20 selected features (gain & raw train missingness)
  14_seed_consistency_slope.png       - Paired seed slope plots (42, 100, 2024)

Outputs under ``reports/tables/``:
  master_leaderboard.{csv,md,tex}
  paired_win_loss_table.{csv,md}
  model_card_reproducibility.{csv,md}

Usage:
    python scripts/generate_extended_visuals.py
"""

from __future__ import annotations

import ast
import glob
import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.csv as pv
import torch
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROCESSED_DIR, RAW_DIR, SCHEMA_PATH, SYNTHETIC_DIR
from utils.logger import get_logger

logger = get_logger(__name__)

V1_DIR = SYNTHETIC_DIR / "benchmark_v1"
V2_DIR = SYNTHETIC_DIR / "benchmark_v2"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
TBL_DIR = PROJECT_ROOT / "reports" / "tables"

PALETTE = {
    "none": "#4A5568",
    "class_weights": "#A0AEC0",
    "smotenc": "#009E73",
    "ctgan": "#D55E00",
    "tvae": "#CC79A7",
    "tabddpm": "#0072B2",
    "floor": "#2D3748",
    "later": "#E69F00",
}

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


def _save(fig: plt.Figure, out_dir: Path, filename: str, dpi: int) -> Path:
    path = out_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    logger.info("Saved figure -> %s", path)
    return path


def _fmt_ms(vals: list[float] | pd.Series, decimals: int = 4) -> str:
    arr = [float(v) for v in vals if pd.notna(v) and np.isfinite(float(v))]
    if not arr:
        return "NA"
    if len(arr) == 1:
        return f"{arr[0]:.{decimals}f}"
    return f"{np.mean(arr):.{decimals}f} ± {np.std(arr, ddof=1):.{decimals}f}"


def _load_all():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    v1_cells = pd.read_csv(V1_DIR / "benchmark_v1_cells.csv")
    v2_aug = pd.read_csv(V2_DIR / "v2_augmentation_cells.csv")
    v2_fid = pd.read_csv(V2_DIR / "v2_fidelity.csv")
    v2_priv = pd.read_csv(V2_DIR / "v2_privacy.csv")
    v2_tstr = pd.read_csv(V2_DIR / "v2_tstr.csv")

    v1_keep = v1_cells[v1_cells["method"].isin(["none", "class_weights", "smotenc"])].copy()
    v1_keep["family"] = v1_keep["method"]
    v2_keep = v2_aug.copy()
    v2_keep["family"] = v2_keep["generator"]
    v2_keep["method"] = v2_keep["generator"]
    cols = [
        "cell_key", "family", "method", "ratio", "seed",
        "val_pr_auc", "pr_auc", "pr_auc_lift_vs_none",
        "f1", "recall_at_p50", "test_precision_p50",
        "recall_at_p80", "test_precision_p80",
    ]
    aug_all = pd.concat([v1_keep[cols], v2_keep[cols]], ignore_index=True)
    return schema, v1_cells, aug_all, v2_fid, v2_priv, v2_tstr


def fig_09_dataset_timeline_and_drift(out_dir: Path, dpi: int) -> Path:
    tr = pd.read_parquet(PROCESSED_DIR / "train.parquet", columns=["TransactionDT", "isFraud"])
    va = pd.read_parquet(PROCESSED_DIR / "val.parquet", columns=["TransactionDT", "isFraud"])
    te = pd.read_parquet(PROCESSED_DIR / "test.parquet", columns=["TransactionDT", "isFraud"])

    tr["split"] = "train"
    va["split"] = "val"
    te["split"] = "test"
    all_df = pd.concat([tr, va, te], ignore_index=True)
    all_df["day"] = (all_df["TransactionDT"] - all_df["TransactionDT"].min()) / 86400.0
    all_df["week"] = np.floor(all_df["day"] / 7.0).astype(int)

    weekly = all_df.groupby("week").agg(
        volume=("isFraud", "size"),
        fraud_rate=("isFraud", "mean"),
    ).reset_index()

    tr_end = float((tr["TransactionDT"].max() - tr["TransactionDT"].min()) / 86400.0 / 7.0)
    va_end = float((va["TransactionDT"].max() - tr["TransactionDT"].min()) / 86400.0 / 7.0)
    max_w = float(weekly["week"].max())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 6.2), sharex=True)
    for ax in (ax1, ax2):
        ax.axvspan(0, tr_end, color="#0072B2", alpha=0.07)
        ax.axvspan(tr_end, va_end, color="#E69F00", alpha=0.09)
        ax.axvspan(va_end, max_w + 1, color="#D55E00", alpha=0.08)
        ax.axvline(tr_end, color="#2D3748", linestyle="--", linewidth=1.1)
        ax.axvline(va_end, color="#2D3748", linestyle="--", linewidth=1.1)

    ax1.bar(weekly["week"], weekly["volume"], color="#4A5568", width=0.82, alpha=0.85)
    ax1.set_ylabel("Transactions / Week")
    ax1.set_title("IEEE-CIS Chronological Split Timeline: Weekly Volume & Fraud Rate")
    y_top = weekly["volume"].max() * 1.12
    ax1.set_ylim(0, y_top)
    ax1.text(tr_end / 2, y_top * 0.91, f"TRAIN\n(60%, n={len(tr):,}, {tr['isFraud'].mean()*100:.2f}% fraud)", ha="center", va="top", fontsize=9, fontweight="bold", color="#0072B2")
    ax1.text((tr_end + va_end) / 2, y_top * 0.91, f"VAL\n(20%, n={len(va):,}, {va['isFraud'].mean()*100:.2f}%)", ha="center", va="top", fontsize=9, fontweight="bold", color="#B7791F")
    ax1.text((va_end + max_w + 1) / 2, y_top * 0.91, f"TEST\n(20%, n={len(te):,}, {te['isFraud'].mean()*100:.2f}%)", ha="center", va="top", fontsize=9, fontweight="bold", color="#C05621")

    ax2.plot(weekly["week"], weekly["fraud_rate"] * 100.0, color="#D55E00", marker="o", markersize=4.5, linewidth=2.0)
    ax2.axhline(tr["isFraud"].mean() * 100.0, color="#0072B2", linestyle=":", linewidth=1.2, label=f"Train mean ({tr['isFraud'].mean()*100:.2f}%)")
    ax2.set_xlabel("Weeks Since First Transaction (TransactionDT)")
    ax2.set_ylabel("Fraud Rate (%)")
    ax2.set_xlim(-0.5, max_w + 0.8)
    ax2.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    return _save(fig, out_dir, "09_dataset_timeline_and_drift.png", dpi)


def fig_10_full_50feature_ks_heatmap(schema: dict[str, Any], out_dir: Path, dpi: int) -> Path:
    num_cols = schema["meta"]["numeric_features"]
    cat_cols = schema["meta"]["categorical_features"]
    fids = {}
    for g in ("ctgan", "tvae", "tabddpm"):
        p = sorted(glob.glob(str(V2_DIR / "cache" / f"{g}_fidelity_seed42_*.json")))[0]
        fids[g] = json.loads(Path(p).read_text(encoding="utf-8"))

    rows = []
    for col in num_cols:
        rows.append(
            {
                "feature": col,
                "Drift Floor": fids["ctgan"]["drift_floor_train_vs_later"]["numeric_per_column"][col]["ks"],
                "CTGAN": fids["ctgan"]["synth_vs_later"]["numeric_per_column"][col]["ks"],
                "TVAE": fids["tvae"]["synth_vs_later"]["numeric_per_column"][col]["ks"],
                "TabDDPM": fids["tabddpm"]["synth_vs_later"]["numeric_per_column"][col]["ks"],
            }
        )
    for col in cat_cols:
        rows.append(
            {
                "feature": f"{col} (TVD)",
                "Drift Floor": fids["ctgan"]["drift_floor_train_vs_later"]["categorical_per_column"][col],
                "CTGAN": fids["ctgan"]["synth_vs_later"]["categorical_per_column"][col],
                "TVAE": fids["tvae"]["synth_vs_later"]["categorical_per_column"][col],
                "TabDDPM": fids["tabddpm"]["synth_vs_later"]["categorical_per_column"][col],
            }
        )
    mat_df = pd.DataFrame(rows).set_index("feature")
    mat_df = mat_df.sort_values("CTGAN", ascending=False)

    # Plot as 2 side-by-side blocks of 25 features so every label is sharp & legible!
    half = 25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 9.2), gridspec_kw={"wspace": 0.48})
    vmax = 0.45
    im = None
    for ax, chunk, subtitle in (
        (ax1, mat_df.iloc[:half], "Top 25 Highest-Error Features (by CTGAN)"),
        (ax2, mat_df.iloc[half:], "Remaining 25 Features"),
    ):
        arr = chunk.to_numpy(dtype=float)
        im = ax.imshow(arr, cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(chunk.columns, fontsize=9.5, fontweight="bold")
        ax.set_yticks(np.arange(len(chunk)))
        ax.set_yticklabels(chunk.index, fontsize=8.2)
        ax.set_title(subtitle, fontsize=10.5, pad=8)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                txt_col = "white" if val > 0.28 else "#1A202C"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.9, color=txt_col)
        ax.grid(False)

    cbar = fig.colorbar(im, ax=[ax1, ax2], fraction=0.025, pad=0.03)
    cbar.set_label("KS Statistic (numeric) / TVD (categorical)", fontsize=10)
    fig.suptitle("Full 50-Feature Marginal Fidelity Heatmap vs. Real Later Fraud (seed=42)", fontsize=13.5, fontweight="bold", y=0.98)
    return _save(fig, out_dir, "10_full_50feature_ks_heatmap.png", dpi)


def fig_12_pareto_utility_fidelity_speed(
    aug_all: pd.DataFrame,
    v2_fid: pd.DataFrame,
    v2_priv: pd.DataFrame,
    v2_tstr: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: TSTR PR-AUC vs Corr MAE (bubble size = legit fit time minutes)
    gens = ["ctgan", "tvae", "tabddpm"]
    for g in gens:
        t_pr = float(v2_tstr[v2_tstr["generator"] == g]["pr_auc"].mean())
        c_mae = float(v2_fid[v2_fid["generator"] == g]["corr_mae"].mean())
        fit_m = float(v2_tstr[v2_tstr["generator"] == g]["legit_fit_sec"].mean()) / 60.0
        ax1.scatter(c_mae, t_pr, s=fit_m * 30.0, color=PALETTE[g], alpha=0.8, edgecolor="#1A202C", linewidth=1.2, zorder=4)
        offset = (28, 12) if g == "tabddpm" else (-10, 24)
        ax1.annotate(
            f"{g.upper()}\n({fit_m:.1f} min, TSTR={t_pr:.3f})",
            (c_mae, t_pr), xytext=offset, textcoords="offset points",
            ha="center", fontsize=8.5, fontweight="bold", color="#1A202C",
        )
    floor_c = float(v2_fid["floor_corr_mae"].mean())
    ax1.axvline(floor_c, color=PALETTE["floor"], linestyle="--", linewidth=1.2, label=f"Drift floor Corr MAE ({floor_c:.4f})")
    ax1.set_xlabel("Correlation Matrix MAE (lower is better → left)")
    ax1.set_ylabel("TSTR PR-AUC (higher is better → up)")
    ax1.set_xlim(0.056, 0.125)
    ax1.set_ylim(0.18, 0.45)
    ax1.set_title("Standalone Replacement Pareto Frontier\n(bubble area ∝ 50k legit GPU fit time)")
    ax1.legend(loc="lower left", fontsize=8.3)

    # Right: Best Augmentation PR-AUC per family vs DCR In-Time Share
    best_aug = [
        ("SMOTENC 0.5x*", "smotenc_0.5x", SMOTENC_POS_CTRL_DCR["in_time"], PALETTE["smotenc"]),
        ("TabDDPM 0.5x", "tabddpm_0.5x", float(v2_priv[v2_priv["generator"] == "tabddpm"]["dcr_in_time_share"].mean()), PALETTE["tabddpm"]),
        ("TVAE 0.5x", "tvae_0.5x", float(v2_priv[v2_priv["generator"] == "tvae"]["dcr_in_time_share"].mean()), PALETTE["tvae"]),
        ("CTGAN 0.5x", "ctgan_0.5x", float(v2_priv[v2_priv["generator"] == "ctgan"]["dcr_in_time_share"].mean()), PALETTE["ctgan"]),
    ]
    none_pr = float(aug_all[aug_all["cell_key"] == "none"]["pr_auc"].mean())
    ax2.axhline(none_pr, color=PALETTE["none"], linestyle="--", linewidth=1.2, label=f"Raw train none ({none_pr:.4f})")
    ax2.axvline(0.50, color="#2D3748", linestyle=":", linewidth=1.1, label="DCR random ideal (0.50)")
    ax2.axvline(0.60, color="#E53E3E", linestyle=":", linewidth=1.2, label="DCR heuristic flag (0.60)")
    for lbl, ck, dcr_val, col in best_aug:
        pr = float(aug_all[aug_all["cell_key"] == ck]["pr_auc"].mean())
        ax2.scatter(dcr_val, pr, s=160, color=col, edgecolor="#1A202C", linewidth=1.1, zorder=4)
        dy = -26 if lbl.startswith("CTGAN") else 11
        dx = -28 if lbl.startswith("SMOTENC") else 0
        ax2.annotate(f"{lbl}\n({pr:.4f})", (dcr_val, pr), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=8.3, fontweight="bold")
    ax2.set_xlabel("DCR In-Time Share Closer to Members (closer to 0.50 = less proximal)")
    ax2.set_ylabel("Augmentation Test PR-AUC (higher is better)")
    ax2.set_xlim(0.47, 0.625)
    ax2.set_ylim(0.465, 0.508)
    ax2.set_title("Augmentation Utility vs. Empirical Proximity Trade-Off")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Utility, Fidelity, Privacy & Efficiency Pareto Summary", fontsize=13.5, fontweight="bold", y=1.02)
    fig.text(0.01, -0.04, "*SMOTENC DCR is from the single-seed (42) positive-control check; generators show 3-seed means.", fontsize=8.0, color="#4A5568")
    fig.tight_layout()
    return _save(fig, out_dir, "12_pareto_utility_fidelity_speed.png", dpi)


def fig_13_feature_missingness_and_gain(schema: dict[str, Any], out_dir: Path, dpi: int) -> Path:
    selected = schema["meta"]["selected_features"]
    gains = schema["meta"].get("all_candidate_gains_top25", {})
    top_feats = list(gains.keys())[:20]

    # Compute exact raw train missingness using PyArrow include_columns with string nulls enabled.
    tr_ids = pd.read_parquet(PROCESSED_DIR / "train.parquet", columns=["TransactionID"])
    raw_tx = pv.read_csv(
        RAW_DIR / "train_transaction.csv",
        convert_options=pv.ConvertOptions(
            include_columns=["TransactionID", *top_feats],
            strings_can_be_null=True,
            null_values=["", "NA", "NaN", "nan", "null", "NULL"],
        ),
    ).to_pandas()
    raw_tr = raw_tx.merge(tr_ids, on="TransactionID", how="inner")
    miss_rates = {c: float(raw_tr[c].isna().mean() * 100.0) for c in top_feats}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 6.2), sharey=True)
    y = np.arange(len(top_feats))[::-1]
    gain_vals = [float(gains[c]) for c in top_feats]
    miss_vals = [miss_rates[c] for c in top_feats]

    ax1.barh(y, gain_vals, color="#0072B2", height=0.68)
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_feats, fontsize=9.2)
    ax1.set_xlabel("Train-Only Feature Selection Gain (Phase 1.1)")
    ax1.set_title("Top 20 Selected Features by Gain")
    ax1.set_xscale("log")

    bar_cols = ["#D55E00" if m > 50 else "#009E73" if m < 10 else "#E69F00" for m in miss_vals]
    ax2.barh(y, miss_vals, color=bar_cols, height=0.68)
    ax2.axvline(80.0, color="#E53E3E", linestyle="--", linewidth=1.2, label="Drop threshold (80%)")
    for yi, m in zip(y, miss_vals):
        ax2.text(m + 1.2, yi, f"{m:.1f}%", va="center", fontsize=8.0, color="#1A202C")
    ax2.set_xlim(0, 92)
    ax2.set_xlabel("Raw Train Missingness Rate (%)")
    ax2.set_title("Missingness Before Train-Only Imputation")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(f"Phase 1.1 Fixed 50-Feature Schema Diagnostics (Top 20 of {len(selected)} Selected Features)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, out_dir, "13_feature_missingness_and_gain.png", dpi)


def fig_14_seed_consistency_slope(aug_all: pd.DataFrame, out_dir: Path, dpi: int) -> Path:
    compare_cells = [
        ("smotenc_0.5x", "SMOTENC 0.5x (3/3 wins)", PALETTE["smotenc"]),
        ("class_weights", "Class Weights (0/3 wins)", PALETTE["class_weights"]),
        ("tabddpm_0.5x", "TabDDPM 0.5x (0/3 wins)", PALETTE["tabddpm"]),
        ("tvae_0.5x", "TVAE 0.5x (0/3 wins)", PALETTE["tvae"]),
        ("ctgan_0.5x", "CTGAN 0.5x (0/3 wins)", PALETTE["ctgan"]),
    ]
    seeds = [42, 100, 2024]
    seed_styles = {42: "-", 100: "--", 2024: ":"}
    seed_markers = {42: "o", 100: "s", 2024: "^"}

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 4.3), sharey=True)
    for ax, (ck, title, col) in zip(axes, compare_cells):
        for s in seeds:
            pr_none = float(aug_all[(aug_all["cell_key"] == "none") & (aug_all["seed"] == s)]["pr_auc"].iloc[0])
            pr_cmp = float(aug_all[(aug_all["cell_key"] == ck) & (aug_all["seed"] == s)]["pr_auc"].iloc[0])
            ax.plot([0, 1], [pr_none, pr_cmp], color=col, linestyle=seed_styles[s], linewidth=2.0, alpha=0.9, label=f"Seed {s}")
            ax.scatter([0], [pr_none], color=PALETTE["none"], marker=seed_markers[s], s=48, zorder=4)
            ax.scatter([1], [pr_cmp], color=col, marker=seed_markers[s], s=48, zorder=4)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["none", ck.replace("_0.5x", "")], fontsize=9.2)
        ax.set_xlim(-0.2, 1.2)
        ax.set_title(title, fontsize=10)
        if ck == "smotenc_0.5x":
            ax.set_ylabel("Test PR-AUC")
            ax.legend(fontsize=8.0, loc="lower right")
    ax_lim = (0.455, 0.506)
    axes[0].set_ylim(*ax_lim)

    fig.suptitle("Paired Seed Consistency: Raw Train (none) → Each Method (Best Ratio)", fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    return _save(fig, out_dir, "14_seed_consistency_slope.png", dpi)


def build_tables(
    schema: dict[str, Any],
    aug_all: pd.DataFrame,
    v2_fid: pd.DataFrame,
    v2_priv: pd.DataFrame,
    v2_tstr: pd.DataFrame,
    tbl_dir: Path,
) -> None:
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master Leaderboard (CSV + Markdown + LaTeX)
    order = [
        "smotenc_0.5x", "smotenc_1x", "smotenc_2x",
        "none", "class_weights",
        "tvae_0.5x", "tabddpm_0.5x", "tabddpm_1x", "tvae_1x",
        "ctgan_0.5x", "tabddpm_2x", "tvae_2x", "ctgan_1x", "ctgan_2x",
    ]
    master_rows = []
    for ck in order:
        sub = aug_all[aug_all["cell_key"] == ck]
        fam = sub["family"].iloc[0]
        is_gen = fam in ("ctgan", "tvae", "tabddpm")
        f_sub = v2_fid[v2_fid["generator"] == fam] if is_gen else pd.DataFrame()
        p_sub = v2_priv[v2_priv["generator"] == fam] if is_gen else pd.DataFrame()
        t_sub = v2_tstr[v2_tstr["generator"] == fam] if is_gen else pd.DataFrame()
        master_rows.append(
            {
                "Cell": ck,
                "Family": fam,
                "Aug PR-AUC": _fmt_ms(sub["pr_auc"]),
                "Lift vs none": _fmt_ms(sub["pr_auc_lift_vs_none"]),
                "F1": _fmt_ms(sub["f1"]),
                "R@P80 (Prec)": f"{_fmt_ms(sub['recall_at_p80'])} ({_fmt_ms(sub['test_precision_p80'])})",
                "TSTR PR-AUC": _fmt_ms(t_sub["pr_auc"]) if is_gen else "NA",
                "KS": _fmt_ms(f_sub["mean_ks"]) if is_gen else "NA",
                "Norm W": _fmt_ms(f_sub["mean_w_norm"]) if is_gen else "NA",
                "TVD": _fmt_ms(f_sub["mean_tvd"]) if is_gen else "NA",
                "Corr MAE": _fmt_ms(f_sub["corr_mae"]) if is_gen else "NA",
                "C2ST AUC": _fmt_ms(f_sub["c2st_auc"]) if is_gen else "NA",
                "DCR In-Time": _fmt_ms(p_sub["dcr_in_time_share"]) if is_gen else ("0.5988*" if fam == "smotenc" else "NA"),
                "MIA In-Time": _fmt_ms(p_sub["mia_in_time_auc"]) if is_gen else "NA",
            }
        )
    mdf = pd.DataFrame(master_rows)
    mdf.to_csv(tbl_dir / "master_leaderboard.csv", index=False)

    md_lines = [
        "# Master V1 + V2 Leaderboard",
        "",
        "All metrics `mean ± std` (`ddof=1`, `n=3` seeds) on untouched chronological IEEE-CIS `test`. `*SMOTENC` DCR is the single-seed (`42`) positive control.",
        "",
        "> **Privacy caveat:** DCR and distance-based MIA measure empirical risk against specific tests only — not guarantees of privacy or regulatory compliance.",
        "",
        "| " + " | ".join(mdf.columns) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(mdf.columns) - 1)) + "|",
    ]
    for _, r in mdf.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in mdf.columns) + " |")
    (tbl_dir / "master_leaderboard.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Ready-to-paste LaTeX table (compact key columns)
    tex_cols = ["Cell", "Aug PR-AUC", "Lift vs none", "TSTR PR-AUC", "KS", "TVD", "Corr MAE", "DCR In-Time", "MIA In-Time"]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Summary of V1 and V2 synthetic fraud generation benchmarks on IEEE-CIS (mean $\pm$ std, $n=3$ seeds, chronological test split).}",
        r"\label{tab:master_leaderboard}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * (len(tex_cols) - 1) + "}",
        r"\toprule",
        " & ".join(tex_cols) + r" \\",
        r"\midrule",
    ]
    for _, r in mdf.iterrows():
        vals = [str(r[c]).replace("_", r"\_").replace("±", r"$\pm$") for c in tex_cols]
        tex_lines.append(" & ".join(vals) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (tbl_dir / "master_leaderboard.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    logger.info("Saved master_leaderboard.{csv,md,tex}")

    # 2. Paired Win/Loss & Inconclusive-Spread Table
    wl_rows = []
    for ck in order:
        if ck == "none":
            continue
        sub = aug_all[aug_all["cell_key"] == ck].sort_values("seed")
        lifts = sub["pr_auc_lift_vs_none"].to_numpy(dtype=float)
        mean_l = float(np.mean(lifts))
        std_l = float(np.std(lifts, ddof=1))
        wins = int(np.sum(lifts > 0))
        verdict = "Consistent (> spread)" if abs(mean_l) > std_l else "Overlaps spread (inconclusive)"
        wl_rows.append(
            {
                "Cell": ck,
                "Wins vs none": f"{wins}/3",
                "Seed 42 Lift": f"{lifts[0]:+.4f}",
                "Seed 100 Lift": f"{lifts[1]:+.4f}",
                "Seed 2024 Lift": f"{lifts[2]:+.4f}",
                "Mean Lift": f"{mean_l:+.4f}",
                "Std Lift (ddof=1)": f"{std_l:.4f}",
                "Spread Check (|mean| > std)": verdict,
            }
        )
    wdf = pd.DataFrame(wl_rows)
    wdf.to_csv(tbl_dir / "paired_win_loss_table.csv", index=False)
    wl_md = [
        "# Paired Per-Seed Win/Loss & Spread Check vs. `none`",
        "",
        "| " + " | ".join(wdf.columns) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(wdf.columns) - 2) + ["---"]) + "|",
    ]
    for _, r in wdf.iterrows():
        wl_md.append("| " + " | ".join(str(r[c]) for c in wdf.columns) + " |")
    (tbl_dir / "paired_win_loss_table.md").write_text("\n".join(wl_md) + "\n", encoding="utf-8")
    logger.info("Saved paired_win_loss_table.{csv,md}")

    # 3. Reproducibility / Model Card Table
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    v1_cells = pd.read_csv(V1_DIR / "benchmark_v1_cells.csv")
    v2_aug = pd.read_csv(V2_DIR / "v2_augmentation_cells.csv")
    card_rows = [
        ("Python Version", platform.python_version()),
        ("OS / Platform", platform.platform()),
        ("GPU", f"{gpu_name} (4 GB VRAM)"),
        ("PyTorch / CUDA", f"{torch.__version__} (cuda={torch.cuda.is_available()})"),
        ("XGBoost", xgb.__version__),
        ("SDV", __import__("sdv").__version__),
        ("Dataset", "IEEE-CIS Fraud Detection (train_transaction + train_identity)"),
        ("Splits (strict < TransactionDT)", "train=354,324 (3.38%) / val=118,108 (3.90%) / test=118,108 (3.44%)"),
        ("Fixed Schema", f"{schema['meta']['n_features']} features ({len(schema['meta']['numeric_features'])} num, {len(schema['meta']['categorical_features'])} cat)"),
        ("ID Freq Encoding", "card1, card2, addr1 (train-only normalized, missing as level, unseen=0, integer: false)"),
        ("Seeds", "[42, 100, 2024] (std ddof=1)"),
        ("Classifier Tuning", "XGBoost hist GPU, 25 Optuna trials (TPESampler), early stopping=50 on real val aucpr"),
        ("CTGAN Config", "epochs=300, bs=1000, pac=10, G/D=(256,256), log1p(TransactionAmt)"),
        ("TVAE Config", "epochs=300, bs=500, emb=128, enc/dec=(128,128), loss_factor=2, log1p(TransactionAmt)"),
        ("TabDDPM Config", "T=500 cosine, epochs=250, bs=512, lr=1e-3, MLP (256,512,512,256), QuantileTransformer"),
        ("Privacy Protocol", "Option A: dedicated 85/15 train-period in-time holdout + later-period control"),
        ("V1 Total XGBoost GPU Time", f"{v1_cells['elapsed_sec'].sum() / 60:.1f} min (24 cells, 600 fits)"),
        ("V2 New Aug XGBoost GPU Time", f"{v2_aug[v2_aug['generator'] != 'ctgan']['elapsed_sec'].sum() / 60:.1f} min (18 cells, 450 fits)"),
        ("V2 TSTR Legit Gen GPU Time", f"{v2_tstr['legit_fit_sec'].sum() / 60:.1f} min (9 fits, 50k rows each)"),
        ("MLflow Store", "sqlite:///mlruns/mlflow.db (synfra-ieee-cis-v1, synfra-ieee-cis-v2)"),
    ]
    cdf = pd.DataFrame(card_rows, columns=["Parameter", "Value"])
    cdf.to_csv(tbl_dir / "model_card_reproducibility.csv", index=False)
    cm_lines = [
        "# Model Card & Reproducibility Ledger",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for _, r in cdf.iterrows():
        cm_lines.append(f"| **{r['Parameter']}** | {r['Value']} |")
    (tbl_dir / "model_card_reproducibility.md").write_text("\n".join(cm_lines) + "\n", encoding="utf-8")
    logger.info("Saved model_card_reproducibility.{csv,md}")


def main() -> None:
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    schema, _, aug_all, v2_fid, v2_priv, v2_tstr = _load_all()
    fig_09_dataset_timeline_and_drift(FIG_DIR, dpi=200)
    fig_10_full_50feature_ks_heatmap(schema, FIG_DIR, dpi=200)
    fig_12_pareto_utility_fidelity_speed(aug_all, v2_fid, v2_priv, v2_tstr, FIG_DIR, dpi=200)
    fig_13_feature_missingness_and_gain(schema, FIG_DIR, dpi=200)
    fig_14_seed_consistency_slope(aug_all, FIG_DIR, dpi=200)
    build_tables(schema, aug_all, v2_fid, v2_priv, v2_tstr, TBL_DIR)
    logger.info("Completed Section A figures (09, 10, 12, 13, 14) and Section B tables.")


if __name__ == "__main__":
    main()
