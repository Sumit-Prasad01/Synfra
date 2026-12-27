"""Self-contained HTML (and optional WeasyPrint PDF) audit report generator for V3.

Honors the project guardrails:
- Uses Jinja2 with autoescape=True.
- Embeds all plots as base64 PNG data URIs.
- Reports multi-seed V1+V2 benchmark tables, fidelity vs. real drift floor,
  augmentation vs. TSTR utility, DCR, MIA with explicit threat model,
  run configuration, and limitations.
- Never claims "DPDP compliant", "GDPR compliant", "safe", "anonymous", or "private".
- Falls back cleanly to HTML if WeasyPrint is unavailable or fails to render.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from jinja2 import Environment

from src.config import (
    BENCHMARK_DIR,
    DCR_FLAG_THRESHOLD,
    MAX_FEATURES,
    N_TRIALS,
    PRIVACY_IN_TIME_HOLDOUT,
    PROJECT_ROOT,
    SEEDS,
    SPLIT_FRACTIONS,
    SYNTHETIC_DIR,
    TSTR_LEGIT_SUBSAMPLE,
)
from src.evaluation.privacy import (
    DCR_DISCLAIMER,
    MIA_INTERPRETATION_NOTE,
    MIA_THREAT_MODEL,
)
from utils.logger import get_logger

logger = get_logger(__name__)

BENCHMARK_V2_DIR: Path = SYNTHETIC_DIR / "benchmark_v2"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
TABLES_DIR: Path = REPORTS_DIR / "tables"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

DEFAULT_REPORT_FIGURES: tuple[tuple[str, str], ...] = (
    ("Augmentation PR-AUC Benchmark (3 Seeds)", "01_augmentation_pr_auc.png"),
    ("Recall vs. Precision Operating Tradeoff", "03_recall_precision_tradeoff.png"),
    ("Statistical Fidelity vs. Real Temporal Drift Floor", "04_fidelity_vs_drift_floor.png"),
    ("TSTR vs. TRTR Utility", "06_tstr_vs_trtr.png"),
    ("Privacy Diagnostics: DCR & MIA", "07_privacy_dcr_and_mia.png"),
    ("DCR Distance Distributions", "11_dcr_distance_distributions.png"),
    ("PR & Calibration Curves (Seed 42)", "15_pr_and_calibration_curves.png"),
    ("MIA ROC Curves (Seed 42)", "16_mia_roc_curves.png"),
)

KAGGLE_DATA_NOTICE = (
    "Synthetic rows derived from the Kaggle IEEE-CIS Fraud Detection dataset should not be "
    "redistributed or published without reviewing the Kaggle competition rules."
)

SDV_LICENSE_NOTICE = (
    "Review SDV (CTGAN/TVAE) license terms before deploying or commercializing this service."
)

NO_COMPLIANCE_DISCLAIMER = (
    "This report evaluates empirical statistical fidelity, downstream utility, and "
    "nearest-neighbor memorization risk against specific tests only. It does NOT establish "
    "formal Differential Privacy or regulatory compliance (including DPDP or GDPR). "
    "Do not describe these synthetic datasets as mathematically guaranteed private, anonymous, or risk-free."
)

AUDIT_LIMITATIONS: tuple[str, ...] = (
    "Fixed 50-feature IEEE-CIS schema only; arbitrary CSV uploads are out of scope for V1-V3.",
    "No formal Differential Privacy (e.g., DP-SGD / DP-CTGAN) is implemented in V1-V3.",
    "TSTR uses a 50,000-row legitimate subsample (plus matching synthetic fraud) rather than all 342k legitimate rows.",
    "TSTR tunes XGBoost hyperparameters and operating thresholds on real validation data (val_is_real=True).",
    "DCR (>0.60 heuristic) and distance-based MIA probe black-box nearest-neighbor memorization only; "
    "a score near 0.50 is not a mathematical privacy guarantee.",
    "Temporal drift between train and later test periods creates an irreducible fidelity floor "
    "(e.g., real train vs. later fraud C2ST AUC is ~0.86).",
    "Local API binds to 127.0.0.1 with no built-in authentication.",
    KAGGLE_DATA_NOTICE,
    SDV_LICENSE_NOTICE,
)

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{{ title }}</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #1d4ed8;
      --warn-bg: #fffbeb;
      --warn-border: #d97706;
      --warn-ink: #78350f;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
      background: var(--bg);
      color: var(--ink);
      margin: 0;
      padding: 24px;
      line-height: 1.5;
      font-size: 13px;
    }
    .container { max-width: 1120px; margin: 0 auto; }
    header {
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 4px solid var(--accent);
      border-radius: 8px;
      padding: 20px 24px;
      margin-bottom: 18px;
    }
    h1 { margin: 0 0 6px 0; font-size: 22px; }
    h2 {
      font-size: 16px;
      margin: 22px 0 10px 0;
      padding-bottom: 4px;
      border-bottom: 2px solid var(--border);
      color: var(--ink);
    }
    h3 { font-size: 13.5px; margin: 14px 0 6px 0; color: var(--muted); }
    .meta { color: var(--muted); font-size: 12px; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 16px 20px;
      margin-bottom: 16px;
    }
    .callout {
      background: var(--warn-bg);
      border-left: 4px solid var(--warn-border);
      color: var(--warn-ink);
      padding: 12px 16px;
      border-radius: 4px;
      margin: 12px 0;
      font-size: 12.5px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin: 12px 0;
    }
    .kpi {
      background: #f1f5f9;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 10px 12px;
    }
    .kpi .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi .value { font-size: 16px; font-weight: 700; margin-top: 2px; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 11.5px;
      margin: 8px 0 14px 0;
    }
    th, td {
      border: 1px solid var(--border);
      padding: 6px 8px;
      text-align: left;
      vertical-align: top;
    }
    th { background: #f1f5f9; font-weight: 600; }
    tr:nth-child(even) td { background: #f8fafc; }
    .fig-grid { display: grid; grid-template-columns: 1fr; gap: 14px; }
    figure {
      margin: 0;
      padding: 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
      page-break-inside: avoid;
    }
    figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
    figcaption { font-size: 11.5px; color: var(--muted); margin-top: 6px; text-align: center; }
    ul { margin: 6px 0; padding-left: 20px; }
    li { margin-bottom: 4px; }
    code { background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 11.5px; }
    footer { color: var(--muted); font-size: 11px; text-align: center; margin-top: 24px; }
  </style>
</head>
<body>
<div class="container">
  <header>
    <h1>{{ title }}</h1>
    <div class="meta">
      Generated: {{ generated_at }} |
      Dataset: IEEE-CIS Fraud Detection (fixed {{ max_features }}-feature schema) |
      Seeds: {{ seeds }} |
      PDF Export: {{ pdf_status }}
    </div>
    <div class="callout">
      <strong>Scope &amp; Disclaimer:</strong> {{ no_compliance_disclaimer }}
    </div>
  </header>

  {% if job %}
  <section class="card">
    <h2>1. Generation Job Summary</h2>
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Job ID</div><div class="value" style="font-size:12px;"><code>{{ job.job_id }}</code></div></div>
      <div class="kpi"><div class="label">Generator</div><div class="value">{{ job.generator }}</div></div>
      <div class="kpi"><div class="label">Augmentation Ratio</div><div class="value">{{ job.ratio }}x</div></div>
      <div class="kpi"><div class="label">Seed</div><div class="value">{{ job.seed }}</div></div>
      <div class="kpi"><div class="label">Synthetic Rows</div><div class="value">{{ job.n_rows }}</div></div>
      <div class="kpi"><div class="label">Pre-Filter Sanity</div><div class="value">{{ job.pre_filter_pass_rate_fmt }}</div></div>
      <div class="kpi"><div class="label">Source Mode</div><div class="value">{{ job.source_mode }}</div></div>
    </div>
    {% if job.metrics_rows %}
    <h3>Job-Specific Evaluation Snapshot</h3>
    <table>
      <thead><tr><th>Metric</th><th>Value</th></tr></thead>
      <tbody>
        {% for row in job.metrics_rows %}
        <tr><td>{{ row.metric }}</td><td>{{ row.value }}</td></tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>
  {% endif %}

  <section class="card">
    <h2>{% if job %}2{% else %}1{% endif %}. Multi-Seed Benchmark Results (V1 &amp; V2)</h2>
    <p class="meta">All metrics are mean &plusmn; std (sample std, <code>ddof=1</code>) across seeds {{ seeds }}, with XGBoost tuned on real <code>val</code> ({{ n_trials }} Optuna trials) and thresholds chosen on <code>val</code> only.</p>
    {% if leaderboard_rows %}
    <table>
      <thead>
        <tr>
          {% for col in leaderboard_cols %}<th>{{ col }}</th>{% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in leaderboard_rows %}
        <tr>
          {% for col in leaderboard_cols %}<td>{{ row[col] }}</td>{% endfor %}
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p class="meta">No master leaderboard CSV available.</p>
    {% endif %}

    {% if win_loss_rows %}
    <h3>Paired Win/Loss vs. No Resampling Baseline</h3>
    <table>
      <thead>
        <tr>
          {% for col in win_loss_cols %}<th>{{ col }}</th>{% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in win_loss_rows %}
        <tr>
          {% for col in win_loss_cols %}<td>{{ row[col] }}</td>{% endfor %}
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>

  <section class="card">
    <h2>{% if job %}3{% else %}2{% endif %}. Statistical Fidelity vs. Real Temporal Drift Floor</h2>
    <p class="meta">Each generator's synthetic fraud pool is compared against held-out later-period real fraud alongside the real <code>train</code>-vs-<code>later</code> drift floor.</p>
    {% if fidelity_rows %}
    <table>
      <thead>
        <tr>
          {% for col in fidelity_cols %}<th>{{ col }}</th>{% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in fidelity_rows %}
        <tr>
          {% for col in fidelity_cols %}<td>{{ row[col] }}</td>{% endfor %}
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p class="meta">No fidelity benchmark data available.</p>
    {% endif %}
  </section>

  <section class="card">
    <h2>{% if job %}4{% else %}3{% endif %}. Utility: Augmentation vs. TSTR</h2>
    <p class="meta">Augmentation combines real training data with synthetic fraud; TSTR trains exclusively on synthetic data ({{ tstr_legit_subsample }} synthetic legitimate + proportional synthetic fraud rows). Validation tuning and thresholding use real <code>val</code> in both settings.</p>
    {% if tstr_rows %}
    <table>
      <thead>
        <tr>
          {% for col in tstr_cols %}<th>{{ col }}</th>{% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in tstr_rows %}
        <tr>
          {% for col in tstr_cols %}<td>{{ row[col] }}</td>{% endfor %}
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p class="meta">No TSTR benchmark data available.</p>
    {% endif %}
  </section>

  <section class="card">
    <h2>{% if job %}5{% else %}4{% endif %}. Privacy &amp; Memorization Diagnostics (DCR &amp; MIA)</h2>
    <p><strong>DCR Protocol:</strong> Equal-sized reference sets using Gower-style distance against an in-time holdout ({{ in_time_holdout_pct }}% of train fraud) and later-period control. Heuristic flag threshold: share closer to members &gt; <code>{{ dcr_flag_threshold }}</code>.</p>
    <p class="meta">{{ dcr_disclaimer }}</p>
    <div class="callout">
      <strong>MIA Threat Model:</strong> {{ mia_threat_model }}<br />
      <strong>Interpretation:</strong> {{ mia_interpretation }}
    </div>
    {% if privacy_rows %}
    <table>
      <thead>
        <tr>
          {% for col in privacy_cols %}<th>{{ col }}</th>{% endfor %}
        </tr>
      </thead>
      <tbody>
        {% for row in privacy_rows %}
        <tr>
          {% for col in privacy_cols %}<td>{{ row[col] }}</td>{% endfor %}
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% else %}
    <p class="meta">No privacy benchmark data available.</p>
    {% endif %}
  </section>

  {% if figures %}
  <section class="card">
    <h2>{% if job %}6{% else %}5{% endif %}. Diagnostic Figures</h2>
    <div class="fig-grid">
      {% for fig in figures %}
      <figure>
        <img src="data:image/png;base64,{{ fig.b64 }}" alt="{{ fig.caption }}" />
        <figcaption>{{ fig.caption }}</figcaption>
      </figure>
      {% endfor %}
    </div>
  </section>
  {% endif %}

  <section class="card">
    <h2>{% if job %}7{% else %}6{% endif %}. Run Configuration &amp; Reproducibility</h2>
    {% if config_rows %}
    <table>
      <thead><tr><th>Parameter</th><th>Value</th></tr></thead>
      <tbody>
        {% for row in config_rows %}
        <tr><td>{{ row.Parameter }}</td><td>{{ row.Value }}</td></tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>

  <section class="card">
    <h2>{% if job %}8{% else %}7{% endif %}. Limitations &amp; Responsible Use</h2>
    <ul>
      {% for item in limitations %}
      <li>{{ item }}</li>
      {% endfor %}
    </ul>
  </section>

  <footer>
    Synfra IEEE-CIS Synthetic Fraud Audit Report &mdash; {{ no_compliance_disclaimer }}
  </footer>
</div>
</body>
</html>
"""


@dataclass
class AuditReportResult:
    """Outputs produced by :func:`generate_audit_report`."""

    html_path: Path
    pdf_path: Path | None
    pdf_available: bool
    pdf_note: str


def _fmt_mean_std(series: pd.Series, decimals: int = 4) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if len(vals) == 0:
        return "NA"
    mean = float(vals.mean())
    if len(vals) == 1:
        return f"{mean:.{decimals}f}"
    std = float(vals.std(ddof=1))
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _df_to_records(df: pd.DataFrame | None) -> tuple[list[str], list[dict[str, str]]]:
    if df is None or df.empty:
        return [], []
    clean = df.fillna("NA").astype(str)
    cols = list(clean.columns)
    return cols, clean.to_dict(orient="records")


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Failed to read CSV %s: %s", path, exc)
        return None


def _summarize_fidelity(fidelity_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if fidelity_df is None or fidelity_df.empty:
        return None
    rows: list[dict[str, str]] = []
    if "floor_ks" in fidelity_df.columns:
        rows.append(
            {
                "Source": "Real drift floor (train vs later)",
                "KS": _fmt_mean_std(fidelity_df["floor_ks"]),
                "Norm W": _fmt_mean_std(fidelity_df["floor_w_norm"]),
                "TVD": _fmt_mean_std(fidelity_df["floor_tvd"]),
                "Corr MAE": _fmt_mean_std(fidelity_df["floor_corr_mae"]),
                "C2ST AUC": _fmt_mean_std(fidelity_df["floor_c2st_auc"]),
            }
        )
    for gen, grp in fidelity_df.groupby("generator", sort=False):
        rows.append(
            {
                "Source": str(gen),
                "KS": _fmt_mean_std(grp["mean_ks"]),
                "Norm W": _fmt_mean_std(grp["mean_w_norm"]),
                "TVD": _fmt_mean_std(grp["mean_tvd"]),
                "Corr MAE": _fmt_mean_std(grp["corr_mae"]),
                "C2ST AUC": _fmt_mean_std(grp["c2st_auc"]),
            }
        )
    return pd.DataFrame(rows)


def _summarize_tstr(tstr_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if tstr_df is None or tstr_df.empty:
        return None
    rows: list[dict[str, str]] = []
    for gen, grp in tstr_df.groupby("generator", sort=False):
        rows.append(
            {
                "Generator": str(gen),
                "Synth Rows": str(int(grp["n_synth_rows"].iloc[0])) if "n_synth_rows" in grp else "NA",
                "TSTR PR-AUC": _fmt_mean_std(grp["pr_auc"]),
                "TRTR PR-AUC (real)": _fmt_mean_std(grp["trtr_pr_auc"]),
                "TSTR / TRTR": _fmt_mean_std(grp["tstr_to_trtr_ratio"], decimals=3),
                "F1 (val thresh)": _fmt_mean_std(grp["f1"]),
                "R@P80": _fmt_mean_std(grp["recall_at_p80"]),
                "Val Is Real": str(bool(grp["val_is_real"].iloc[0])) if "val_is_real" in grp else "True",
            }
        )
    return pd.DataFrame(rows)


def _summarize_privacy(privacy_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if privacy_df is None or privacy_df.empty:
        return None
    rows: list[dict[str, str]] = []
    for gen, grp in privacy_df.groupby("generator", sort=False):
        flag_count = int(grp["dcr_in_time_flag"].fillna(False).astype(bool).sum())
        rows.append(
            {
                "Generator": str(gen),
                "DCR In-Time Share": _fmt_mean_std(grp["dcr_in_time_share"]),
                "DCR Flagged Seeds": f"{flag_count}/{len(grp)}",
                "DCR Later Share": _fmt_mean_std(grp["dcr_later_share"]),
                "Exact Match Rate": _fmt_mean_std(grp["dcr_exact_match"]),
                "MIA In-Time AUC": _fmt_mean_std(grp["mia_in_time_auc"]),
                "MIA Later AUC": _fmt_mean_std(grp["mia_later_auc"]),
            }
        )
    return pd.DataFrame(rows)


def _load_embedded_figures(
    figures_dir: Path | None = None,
    extra_figures: dict[str, bytes] | None = None,
) -> list[dict[str, str]]:
    embedded: list[dict[str, str]] = []
    if extra_figures:
        for caption, png_bytes in extra_figures.items():
            embedded.append(
                {
                    "caption": caption,
                    "b64": base64.b64encode(png_bytes).decode("ascii"),
                }
            )
    if figures_dir and figures_dir.exists():
        for caption, filename in DEFAULT_REPORT_FIGURES:
            fpath = figures_dir / filename
            if fpath.is_file():
                embedded.append(
                    {
                        "caption": caption,
                        "b64": base64.b64encode(fpath.read_bytes()).decode("ascii"),
                    }
                )
    return embedded


def _format_job_context(job_info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job_info:
        return None
    pass_rate = job_info.get("pre_filter_pass_rate")
    pass_rate_fmt = (
        f"{float(pass_rate) * 100:.2f}%"
        if pass_rate is not None and not pd.isna(pass_rate)
        else "NA"
    )
    metrics_rows: list[dict[str, str]] = []
    metrics = job_info.get("metrics") or {}
    for k, v in metrics.items():
        if isinstance(v, (dict, list)):
            val_str = json.dumps(v)
        elif isinstance(v, float):
            val_str = f"{v:.4f}"
        else:
            val_str = str(v)
        metrics_rows.append({"metric": str(k), "value": val_str})

    return {
        "job_id": str(job_info.get("job_id", "NA")),
        "generator": str(job_info.get("generator", "NA")).upper(),
        "ratio": job_info.get("ratio", "NA"),
        "seed": job_info.get("seed", "NA"),
        "n_rows": job_info.get("n_rows", "NA"),
        "pre_filter_pass_rate_fmt": pass_rate_fmt,
        "source_mode": str(job_info.get("source_mode", "NA")),
        "metrics_rows": metrics_rows,
    }


def load_benchmark_bundle(
    v1_dir: Path = BENCHMARK_DIR,
    v2_dir: Path = BENCHMARK_V2_DIR,
    tables_dir: Path = TABLES_DIR,
) -> dict[str, pd.DataFrame | None]:
    """Load available V1+V2 benchmark CSVs from disk without failing on missing files."""
    leaderboard = _safe_read_csv(tables_dir / "master_leaderboard.csv")
    if leaderboard is None:
        leaderboard = _safe_read_csv(v1_dir / "benchmark_v1_summary.csv")
    return {
        "leaderboard": leaderboard,
        "win_loss": _safe_read_csv(tables_dir / "paired_win_loss_table.csv"),
        "v1_summary": _safe_read_csv(v1_dir / "benchmark_v1_summary.csv"),
        "v2_augmentation": _safe_read_csv(v2_dir / "v2_augmentation_cells.csv"),
        "v2_fidelity": _safe_read_csv(v2_dir / "v2_fidelity.csv"),
        "v2_tstr": _safe_read_csv(v2_dir / "v2_tstr.csv"),
        "v2_privacy": _safe_read_csv(v2_dir / "v2_privacy.csv"),
        "model_card": _safe_read_csv(tables_dir / "model_card_reproducibility.csv"),
    }


def render_audit_html(
    *,
    title: str = "Synfra Synthetic Fraud Audit Report (IEEE-CIS)",
    job_info: dict[str, Any] | None = None,
    leaderboard_df: pd.DataFrame | None = None,
    win_loss_df: pd.DataFrame | None = None,
    fidelity_df: pd.DataFrame | None = None,
    tstr_df: pd.DataFrame | None = None,
    privacy_df: pd.DataFrame | None = None,
    model_card_df: pd.DataFrame | None = None,
    figures_dir: Path | None = FIGURES_DIR,
    extra_figures: dict[str, bytes] | None = None,
    pdf_status: str = "Pending",
) -> str:
    """Render a self-contained Jinja2 HTML audit report with autoescape enabled."""
    env = Environment(autoescape=True)
    template = env.from_string(_HTML_TEMPLATE)

    leaderboard_cols, leaderboard_rows = _df_to_records(leaderboard_df)
    win_loss_cols, win_loss_rows = _df_to_records(win_loss_df)
    fidelity_cols, fidelity_rows = _df_to_records(_summarize_fidelity(fidelity_df))
    tstr_cols, tstr_rows = _df_to_records(_summarize_tstr(tstr_df))
    privacy_cols, privacy_rows = _df_to_records(_summarize_privacy(privacy_df))

    if model_card_df is not None and not model_card_df.empty:
        config_rows = model_card_df.fillna("NA").astype(str).to_dict(orient="records")
    else:
        config_rows = [
            {"Parameter": "Schema", "Value": f"Fixed IEEE-CIS ({MAX_FEATURES} features max)"},
            {"Parameter": "Chronological Splits", "Value": str(SPLIT_FRACTIONS)},
            {"Parameter": "Seeds", "Value": str(list(SEEDS))},
            {"Parameter": "Optuna Trials", "Value": str(N_TRIALS)},
            {"Parameter": "TSTR Legit Subsample", "Value": f"{TSTR_LEGIT_SUBSAMPLE:,}"},
            {"Parameter": "DCR Flag Threshold", "Value": f"> {DCR_FLAG_THRESHOLD:.2f}"},
            {"Parameter": "In-Time Privacy Holdout", "Value": f"{PRIVACY_IN_TIME_HOLDOUT * 100:.0f}%"},
        ]

    figures = _load_embedded_figures(figures_dir=figures_dir, extra_figures=extra_figures)

    return template.render(
        title=title,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        max_features=MAX_FEATURES,
        seeds=list(SEEDS),
        n_trials=N_TRIALS,
        tstr_legit_subsample=f"{TSTR_LEGIT_SUBSAMPLE:,}",
        dcr_flag_threshold=f"{DCR_FLAG_THRESHOLD:.2f}",
        in_time_holdout_pct=f"{PRIVACY_IN_TIME_HOLDOUT * 100:.0f}",
        pdf_status=pdf_status,
        no_compliance_disclaimer=NO_COMPLIANCE_DISCLAIMER,
        dcr_disclaimer=DCR_DISCLAIMER,
        mia_threat_model=MIA_THREAT_MODEL,
        mia_interpretation=MIA_INTERPRETATION_NOTE,
        limitations=AUDIT_LIMITATIONS,
        job=_format_job_context(job_info),
        leaderboard_cols=leaderboard_cols,
        leaderboard_rows=leaderboard_rows,
        win_loss_cols=win_loss_cols,
        win_loss_rows=win_loss_rows,
        fidelity_cols=fidelity_cols,
        fidelity_rows=fidelity_rows,
        tstr_cols=tstr_cols,
        tstr_rows=tstr_rows,
        privacy_cols=privacy_cols,
        privacy_rows=privacy_rows,
        config_rows=config_rows,
        figures=figures,
    )


def _try_export_pdf(html_content: str, pdf_path: Path) -> tuple[bool, str]:
    """Attempt PDF export with WeasyPrint; return (success, note) without raising."""
    try:
        import weasyprint  # type: ignore[import-not-found]
    except Exception as exc:
        msg = f"PDF export unavailable (WeasyPrint import failed: {exc}); HTML report delivered."
        logger.warning(msg)
        return False, msg

    try:
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        weasyprint.HTML(string=html_content).write_pdf(str(pdf_path))
        return True, f"PDF exported to {pdf_path.name}"
    except Exception as exc:
        msg = f"PDF export unavailable (WeasyPrint render failed: {exc}); HTML report delivered."
        logger.warning(msg)
        return False, msg


def generate_audit_report(
    output_dir: Path,
    *,
    basename: str = "audit_report",
    title: str = "Synfra Synthetic Fraud Audit Report (IEEE-CIS)",
    job_info: dict[str, Any] | None = None,
    bundle: dict[str, pd.DataFrame | None] | None = None,
    figures_dir: Path | None = FIGURES_DIR,
    extra_figures: dict[str, bytes] | None = None,
    export_pdf: bool = True,
) -> AuditReportResult:
    """Build and write a self-contained HTML audit report and optional PDF fallback."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = bundle if bundle is not None else load_benchmark_bundle()

    html_path = output_dir / f"{basename}.html"
    pdf_path = output_dir / f"{basename}.pdf"

    # First render HTML so WeasyPrint (if present) gets the full document.
    pdf_available = False
    pdf_note = "PDF export disabled; HTML report delivered."

    initial_html = render_audit_html(
        title=title,
        job_info=job_info,
        leaderboard_df=data.get("leaderboard"),
        win_loss_df=data.get("win_loss"),
        fidelity_df=data.get("v2_fidelity"),
        tstr_df=data.get("v2_tstr"),
        privacy_df=data.get("v2_privacy"),
        model_card_df=data.get("model_card"),
        figures_dir=figures_dir,
        extra_figures=extra_figures,
        pdf_status="Attempted" if export_pdf else "Disabled (HTML only)",
    )

    if export_pdf:
        pdf_available, pdf_note = _try_export_pdf(initial_html, pdf_path)

    final_html = render_audit_html(
        title=title,
        job_info=job_info,
        leaderboard_df=data.get("leaderboard"),
        win_loss_df=data.get("win_loss"),
        fidelity_df=data.get("v2_fidelity"),
        tstr_df=data.get("v2_tstr"),
        privacy_df=data.get("v2_privacy"),
        model_card_df=data.get("model_card"),
        figures_dir=figures_dir,
        extra_figures=extra_figures,
        pdf_status="Available" if pdf_available else f"Unavailable ({pdf_note})",
    )
    html_path.write_text(final_html, encoding="utf-8")
    logger.info("Wrote audit report HTML to %s (pdf_available=%s)", html_path, pdf_available)

    return AuditReportResult(
        html_path=html_path,
        pdf_path=pdf_path if pdf_available else None,
        pdf_available=pdf_available,
        pdf_note=pdf_note,
    )


def main() -> None:
    """CLI entry point to compile the full V1+V2 audit report into reports/."""
    result = generate_audit_report(REPORTS_DIR, basename="audit_report_v1_v2")
    logger.info("Audit report result: html=%s pdf=%s note=%s", result.html_path, result.pdf_path, result.pdf_note)


if __name__ == "__main__":
    main()
