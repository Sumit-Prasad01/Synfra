"""Streamlit dashboard for Synfra (V3) — fixed 50-feature IEEE-CIS schema.

Strictly talks only to the FastAPI backend via ``API_URL`` (no direct reads of ``data/`` or ``src/``).
Tabs: Results, Fidelity, Utility, Privacy, Downloads.
"""

from __future__ import annotations

import os
import time
from typing import Any

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")


st.set_page_config(
    page_title="Synfra — Synthetic Fraud Benchmark",
    page_icon="🛡️",
    layout="wide",
)


def _api_get_json(path: str, timeout: int = 30) -> Any:
    resp = requests.get(f"{API_URL}{path}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _api_get_bytes(path: str, timeout: int = 60) -> tuple[bytes, requests.structures.CaseInsensitiveDict]:
    resp = requests.get(f"{API_URL}{path}", timeout=timeout)
    resp.raise_for_status()
    return resp.content, resp.headers


@st.cache_data(ttl=60, show_spinner=False)
def load_summary(api_url: str) -> dict[str, Any]:
    resp = requests.get(f"{api_url}/api/v1/benchmark/summary", timeout=30)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=300, show_spinner=False)
def load_figure(api_url: str, filename: str) -> bytes:
    resp = requests.get(f"{api_url}/api/v1/benchmark/figures/{filename}", timeout=30)
    resp.raise_for_status()
    return resp.content


def _show_figure_if_present(available: list[str], filename: str, caption: str) -> None:
    if filename not in available:
        return
    try:
        img = load_figure(API_URL, filename)
        st.image(img, caption=caption)
    except Exception as exc:
        st.warning(f"Could not load figure `{filename}` from API: {exc}")


st.title("Synfra — Synthetic Fraud Data Generator (IEEE-CIS)")
st.caption(
    f"Fixed 50-feature IEEE-CIS schema | Connected API: `{API_URL}` | "
    "No arbitrary CSV upload | No formal Differential Privacy"
)

try:
    health = _api_get_json("/api/v1/health", timeout=10)
    summary = load_summary(API_URL)
except Exception as exc:
    st.error(
        f"Cannot reach FastAPI backend at `{API_URL}`. "
        f"Start it with `python -m api.main`. Error: {exc}"
    )
    st.stop()

disclaimers = summary.get("disclaimers", {})
figures = summary.get("figures", [])

with st.sidebar:
    st.header("System Status")
    st.success(f"API OK — v{health.get('version', '3.0.0')}")
    st.write(f"**Schema:** `{health.get('schema_mode')}`")
    st.write(f"**Seeds:** `{health.get('seeds')}`")
    st.write(f"**Auth:** `{'On' if health.get('auth_enabled') else 'Off (localhost default)'}`")
    if st.button("Refresh benchmark data"):
        load_summary.clear()
        load_figure.clear()
        st.rerun()
    st.divider()
    st.warning(disclaimers.get("kaggle_data_notice", ""))
    st.info(disclaimers.get("sdv_license_notice", ""))

tab_results, tab_fidelity, tab_utility, tab_privacy, tab_downloads = st.tabs(
    ["Results", "Fidelity", "Utility", "Privacy", "Downloads"]
)

# ---------------------------------------------------------------------------
# Tab 1: Results
# ---------------------------------------------------------------------------
with tab_results:
    st.subheader("Multi-Seed Benchmark Leaderboard (V1 + V2)")
    st.info(disclaimers.get("compliance", ""))

    leaderboard = pd.DataFrame(summary.get("leaderboard", []))
    if not leaderboard.empty:
        st.dataframe(leaderboard, hide_index=True)
    else:
        st.warning("No master leaderboard data returned by API.")

    v1_summary = pd.DataFrame(summary.get("v1_summary", []))
    win_loss = pd.DataFrame(summary.get("win_loss", []))
    if not win_loss.empty:
        st.markdown("### Paired Win/Loss vs. No Resampling Baseline")
        st.dataframe(win_loss, hide_index=True)

    _show_figure_if_present(figures, "01_augmentation_pr_auc.png", "Augmentation PR-AUC (3 seeds)")
    _show_figure_if_present(figures, "14_seed_consistency_slope.png", "Seed-by-seed PR-AUC consistency")

    model_card = pd.DataFrame(summary.get("model_card", []))
    if not model_card.empty:
        with st.expander("Run Configuration & Reproducibility Model Card"):
            st.dataframe(model_card, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2: Fidelity
# ---------------------------------------------------------------------------
with tab_fidelity:
    st.subheader("Statistical Fidelity vs. Real Temporal Drift Floor")
    fid_df = pd.DataFrame(summary.get("v2_fidelity", []))
    if not fid_df.empty:
        agg = (
            fid_df.groupby("generator", as_index=False)[
                ["mean_ks", "mean_w_norm", "mean_tvd", "corr_mae", "c2st_auc"]
            ]
            .agg(["mean", "std"])
        )
        agg.columns = [
            f"{a}_{b}" if b else a for a, b in agg.columns.to_flat_index()
        ]
        st.dataframe(agg, hide_index=True)

        # Drift floor callouts
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Drift Floor KS", f"{fid_df['floor_ks'].mean():.4f}")
        c2.metric("Drift Floor Norm W", f"{fid_df['floor_w_norm'].mean():.4f}")
        c3.metric("Drift Floor TVD", f"{fid_df['floor_tvd'].mean():.4f}")
        c4.metric("Drift Floor Corr MAE", f"{fid_df['floor_corr_mae'].mean():.4f}")
        c5.metric("Drift Floor C2ST", f"{fid_df['floor_c2st_auc'].mean():.4f}")

        plot_rows = []
        for metric, col, floor_col in [
            ("Mean KS", "mean_ks", "floor_ks"),
            ("Mean Norm W", "mean_w_norm", "floor_w_norm"),
            ("Mean TVD", "mean_tvd", "floor_tvd"),
            ("Corr MAE", "corr_mae", "floor_corr_mae"),
        ]:
            for gen, grp in fid_df.groupby("generator"):
                plot_rows.append(
                    {"Metric": metric, "Source": gen.upper(), "Value": float(grp[col].mean())}
                )
            plot_rows.append(
                {
                    "Metric": metric,
                    "Source": "Real Drift Floor",
                    "Value": float(fid_df[floor_col].mean()),
                }
            )
        fig = px.bar(
            pd.DataFrame(plot_rows),
            x="Metric",
            y="Value",
            color="Source",
            barmode="group",
            title="Mean Fidelity Distance vs. Real Temporal Drift Floor (lower is better)",
        )
        st.plotly_chart(fig)

    _show_figure_if_present(figures, "04_fidelity_vs_drift_floor.png", "Fidelity vs. real drift floor")
    _show_figure_if_present(figures, "05_fidelity_categorical_and_outliers.png", "Categorical TVD & outlier analysis")
    _show_figure_if_present(figures, "10_full_50feature_ks_heatmap.png", "Full 50-feature KS heatmap")

# ---------------------------------------------------------------------------
# Tab 3: Utility
# ---------------------------------------------------------------------------
with tab_utility:
    st.subheader("Downstream Utility: Augmentation vs. TSTR")
    st.caption(
        "In both Augmentation and TSTR, XGBoost hyperparameters and operating thresholds are tuned "
        "on real validation data (val_is_real=True) and evaluated on the untouched newest real test split."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Augmentation Lift (Real + Synthetic Fraud)")
        v1_sum = pd.DataFrame(summary.get("v1_summary", []))
        v2_aug = pd.DataFrame(summary.get("v2_augmentation", []))
        if not v2_aug.empty:
            v2_grp = (
                v2_aug.groupby(["cell_key", "generator", "ratio"], as_index=False)["pr_auc"]
                .agg(pr_auc_mean="mean", pr_auc_std="std")
            )
            st.dataframe(v2_grp, hide_index=True)
        if not v1_sum.empty:
            st.dataframe(
                v1_sum[["cell", "pr_auc_fmt", "pr_auc_lift_vs_none_fmt", "f1_fmt", "recall_at_p80_fmt"]],
                hide_index=True,
            )

    with col_b:
        st.markdown("### TSTR (Synthetic Train Only vs. Real TRTR)")
        tstr_df = pd.DataFrame(summary.get("v2_tstr", []))
        if not tstr_df.empty:
            tstr_grp = (
                tstr_df.groupby("generator", as_index=False)
                .agg(
                    n_synth_rows=("n_synth_rows", "first"),
                    pr_auc_mean=("pr_auc", "mean"),
                    pr_auc_std=("pr_auc", "std"),
                    trtr_pr_auc_mean=("trtr_pr_auc", "mean"),
                    tstr_to_trtr_mean=("tstr_to_trtr_ratio", "mean"),
                )
            )
            st.dataframe(tstr_grp, hide_index=True)
            fig_tstr = px.bar(
                tstr_grp,
                x="generator",
                y="pr_auc_mean",
                error_y="pr_auc_std",
                title="TSTR Test PR-AUC (mean ± std across 3 seeds)",
                labels={"pr_auc_mean": "PR-AUC", "generator": "Generator"},
            )
            trtr_ref = float(tstr_grp["trtr_pr_auc_mean"].mean())
            fig_tstr.add_hline(y=trtr_ref, line_dash="dash", annotation_text=f"Real TRTR ({trtr_ref:.4f})")
            st.plotly_chart(fig_tstr)
        else:
            st.info("No TSTR results available.")

    _show_figure_if_present(figures, "03_recall_precision_tradeoff.png", "Recall vs. precision operating tradeoff")
    _show_figure_if_present(figures, "06_tstr_vs_trtr.png", "TSTR vs. TRTR comparison")
    _show_figure_if_present(figures, "12_pareto_utility_fidelity_speed.png", "Utility vs. fidelity vs. speed Pareto")

# ---------------------------------------------------------------------------
# Tab 4: Privacy
# ---------------------------------------------------------------------------
with tab_privacy:
    st.subheader("Privacy & Memorization Diagnostics (DCR & MIA)")
    st.warning(
        f"**Important Privacy Caveat:** {disclaimers.get('compliance', '')}\n\n"
        f"**DCR:** {disclaimers.get('dcr', '')}"
    )
    st.info(
        f"**MIA Threat Model:** {disclaimers.get('mia_threat_model', '')}\n\n"
        f"**Interpretation:** {disclaimers.get('mia_interpretation', '')}"
    )

    priv_df = pd.DataFrame(summary.get("v2_privacy", []))
    if not priv_df.empty:
        st.dataframe(priv_df, hide_index=True)
        priv_melt = priv_df.melt(
            id_vars=["generator", "seed"],
            value_vars=["dcr_in_time_share", "mia_in_time_auc"],
            var_name="Metric",
            value_name="Score",
        )
        fig_priv = px.box(
            priv_melt,
            x="generator",
            y="Score",
            color="Metric",
            points="all",
            title="Empirical DCR In-Time Share & MIA In-Time ROC-AUC Across 3 Seeds",
        )
        fig_priv.add_hline(y=0.50, line_dash="dash", annotation_text="Random baseline (0.50)")
        fig_priv.add_hline(y=0.60, line_dash="dot", annotation_text="DCR heuristic flag (0.60)")
        st.plotly_chart(fig_priv)

    _show_figure_if_present(figures, "07_privacy_dcr_and_mia.png", "DCR & MIA summary")
    _show_figure_if_present(figures, "11_dcr_distance_distributions.png", "DCR distance distributions")
    _show_figure_if_present(figures, "16_mia_roc_curves.png", "MIA ROC curves (seed 42)")

    with st.expander("Audit Limitations"):
        for item in summary.get("limitations", []):
            st.markdown(f"- {item}")

# ---------------------------------------------------------------------------
# Tab 5: Downloads (Generate & Poll Jobs via API)
# ---------------------------------------------------------------------------
with tab_downloads:
    st.subheader("Generate Synthetic Fraud Data & Download Audit Report")
    st.caption(
        "Jobs run one at a time in a single-worker backend queue. "
        "By default, pre-computed V1/V2 pools are reused when available."
    )

    with st.form("generate_form"):
        c1, c2, c3, c4 = st.columns(4)
        generator = c1.selectbox("Generator", ["TabDDPM", "TVAE", "CTGAN"])
        ratio = c2.selectbox("Augmentation Ratio", [0.5, 1.0, 2.0])
        seed = c3.number_input("Seed", min_value=0, max_value=2**31 - 1, value=42, step=1)
        force_retrain = c4.checkbox("Force live retrain", value=False)
        submitted = st.form_submit_button("Start Generation Job")

    if submitted:
        try:
            resp = requests.post(
                f"{API_URL}/api/v1/generate",
                json={
                    "generator": generator,
                    "ratio": ratio,
                    "seed": int(seed),
                    "force_retrain": bool(force_retrain),
                },
                timeout=30,
            )
            if resp.status_code == 202:
                payload = resp.json()
                st.session_state["last_job_id"] = payload["job_id"]
                st.success(f"Queued job `{payload['job_id']}` (HTTP 202).")
            else:
                st.error(f"Job rejected (HTTP {resp.status_code}): {resp.text}")
        except Exception as exc:
            st.error(f"Failed to submit job: {exc}")

    # Active / selected job polling
    active_id = st.text_input(
        "Track Job ID",
        value=st.session_state.get("last_job_id", ""),
        placeholder="Paste a UUID returned by POST /api/v1/generate",
    ).strip()

    if active_id:
        col_poll, col_wait = st.columns([1, 1])
        do_wait = col_wait.checkbox("Auto-poll until finished (up to 10s)", value=False)
        if col_poll.button("Check Job Status") or do_wait:
            status_data: dict[str, Any] | None = None
            deadline = time.time() + (10 if do_wait else 0)
            while True:
                try:
                    status_data = _api_get_json(f"/api/v1/status/{active_id}", timeout=15)
                except Exception as exc:
                    st.error(f"Status lookup failed: {exc}")
                    break
                if not do_wait or status_data["status"] in {"done", "failed"} or time.time() >= deadline:
                    break
                time.sleep(0.5)

            if status_data:
                st.json(status_data)
                if status_data["status"] == "done":
                    dl1, dl2 = st.columns(2)
                    try:
                        csv_bytes, _ = _api_get_bytes(f"/api/v1/download/{active_id}/csv")
                        dl1.download_button(
                            "Download Synthetic CSV",
                            data=csv_bytes,
                            file_name=f"synfra_{status_data['generator'].lower()}_{status_data['ratio']}x_seed{status_data['seed']}.csv",
                            mime="text/csv",
                        )
                    except Exception as exc:
                        dl1.warning(f"CSV unavailable: {exc}")

                    try:
                        rep_bytes, rep_headers = _api_get_bytes(f"/api/v1/download/{active_id}/report")
                        is_pdf = "pdf" in rep_headers.get("content-type", "").lower()
                        ext = "pdf" if is_pdf else "html"
                        dl2.download_button(
                            f"Download Audit Report ({ext.upper()})",
                            data=rep_bytes,
                            file_name=f"synfra_audit_{active_id[:8]}.{ext}",
                            mime=rep_headers.get("content-type", "text/html"),
                        )
                        if not is_pdf:
                            st.caption(rep_headers.get("x-pdf-note", "PDF unavailable; delivered HTML."))
                    except Exception as exc:
                        dl2.warning(f"Report unavailable: {exc}")

    st.divider()
    st.markdown("### Recent Jobs")
    try:
        jobs = _api_get_json("/api/v1/jobs?limit=15", timeout=15)
        if jobs:
            jobs_df = pd.DataFrame(jobs)[
                ["job_id", "status", "generator", "ratio", "seed", "source_mode", "n_rows", "updated_at"]
            ]
            st.dataframe(jobs_df, hide_index=True)
        else:
            st.caption("No jobs submitted yet.")
    except Exception as exc:
        st.warning(f"Could not fetch job history: {exc}")
