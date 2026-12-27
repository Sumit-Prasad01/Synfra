"""Unit tests for src/evaluation/report_generator.py (no GPU or Kaggle data required)."""

from __future__ import annotations

import base64
import re
from pathlib import Path

import pandas as pd

from src.evaluation.report_generator import (
    generate_audit_report,
    render_audit_html,
)

# Minimal valid 1x1 PNG bytes
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def _sample_bundle() -> dict[str, pd.DataFrame]:
    return {
        "leaderboard": pd.DataFrame(
            [{"Cell": "tabddpm_0.5x", "Aug PR-AUC": "0.4763 ± 0.0060", "TSTR PR-AUC": "0.3905 ± 0.0205"}]
        ),
        "win_loss": pd.DataFrame([{"Cell": "smotenc_0.5x", "Wins vs none": "3/3"}]),
        "v2_fidelity": pd.DataFrame(
            [
                {
                    "generator": "tabddpm",
                    "seed": 42,
                    "mean_ks": 0.0865,
                    "floor_ks": 0.0300,
                    "mean_w_norm": 0.1835,
                    "floor_w_norm": 0.0700,
                    "mean_tvd": 0.0764,
                    "floor_tvd": 0.0478,
                    "corr_mae": 0.0660,
                    "floor_corr_mae": 0.0679,
                    "c2st_auc": 0.9850,
                    "floor_c2st_auc": 0.8591,
                }
            ]
        ),
        "v2_tstr": pd.DataFrame(
            [
                {
                    "generator": "tabddpm",
                    "seed": 42,
                    "n_synth_rows": 51751,
                    "pr_auc": 0.3669,
                    "trtr_pr_auc": 0.4880,
                    "tstr_to_trtr_ratio": 0.7518,
                    "f1": 0.3643,
                    "recall_at_p80": 0.2434,
                    "val_is_real": True,
                }
            ]
        ),
        "v2_privacy": pd.DataFrame(
            [
                {
                    "generator": "tabddpm",
                    "seed": 42,
                    "dcr_in_time_share": 0.526,
                    "dcr_in_time_flag": False,
                    "dcr_later_share": 0.588,
                    "dcr_exact_match": 0.0,
                    "mia_in_time_auc": 0.5202,
                    "mia_later_auc": 0.5207,
                }
            ]
        ),
        "model_card": pd.DataFrame([{"Parameter": "Seeds", "Value": "[42, 100, 2024]"}]),
    }


def test_render_audit_html_autoescapes_and_embeds_png() -> None:
    html = render_audit_html(
        title="Audit <script>alert(1)</script>",
        job_info={
            "job_id": "test-job",
            "generator": "TabDDPM",
            "ratio": 0.5,
            "seed": 42,
            "n_rows": 100,
            "pre_filter_pass_rate": 0.98,
            "source_mode": "mock",
            "metrics": {"note": "<b>escaped</b>"},
        },
        leaderboard_df=_sample_bundle()["leaderboard"],
        fidelity_df=_sample_bundle()["v2_fidelity"],
        tstr_df=_sample_bundle()["v2_tstr"],
        privacy_df=_sample_bundle()["v2_privacy"],
        figures_dir=None,
        extra_figures={"Tiny Plot": _TINY_PNG},
        pdf_status="Unavailable",
    )

    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;b&gt;escaped&lt;/b&gt;" in html
    assert "data:image/png;base64," in html
    assert "Real drift floor (train vs later)" in html
    assert "MIA Threat Model:" in html
    assert "no better than random guessing" in html
    assert "Kaggle" in html
    assert "SDV" in html
    # Guardrail: must never make false compliance claims.
    lowered = html.lower()
    assert not re.search(r"\b(is|are|fully)\s+(dpdp|gdpr)\s+compliant\b", lowered)
    assert "does not establish formal differential privacy or regulatory compliance" in lowered


def test_generate_audit_report_writes_html_with_pdf_fallback(tmp_path: Path, monkeypatch) -> None:
    import src.evaluation.report_generator as rg

    # Simulate missing WeasyPrint cleanly regardless of host environment.
    monkeypatch.setattr(rg, "_try_export_pdf", lambda html, path: (False, "WeasyPrint missing in test"))

    result = generate_audit_report(
        output_dir=tmp_path,
        basename="unit_report",
        bundle=_sample_bundle(),
        figures_dir=None,
        extra_figures={"Tiny": _TINY_PNG},
        export_pdf=True,
    )

    assert result.html_path.is_file()
    assert result.pdf_path is None
    assert result.pdf_available is False
    assert "WeasyPrint missing in test" in result.pdf_note

    content = result.html_path.read_text(encoding="utf-8")
    assert "Unavailable (WeasyPrint missing in test)" in content
    assert "data:image/png;base64," in content
