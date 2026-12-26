"""Integration tests for Phase 1.5 run_benchmark.py (smoke, resume caching, and reporting)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.run_benchmark import _build_summary, _fmt_mean_std, run_benchmark


def test_fmt_mean_std_handles_na_single_and_ddof1() -> None:
    assert _fmt_mean_std([]) == "NA"
    assert _fmt_mean_std([None, None]) == "NA"
    assert _fmt_mean_std([0.5]) == "0.5000"
    vals = [0.4, 0.5, 0.6]
    expected_std = np.std(vals, ddof=1)
    assert _fmt_mean_std(vals) == f"{0.5:.4f} ± {expected_std:.4f}"


def test_run_benchmark_smoke_and_resume_skip(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench"
    cells_1, summary_1, md_path = run_benchmark(
        methods=("none", "class_weights", "smotenc", "ctgan"),
        ratios=(0.5, 1.0, 2.0),
        seeds=(42,),
        n_trials=2,
        ctgan_epochs=2,
        ctgan_batch_size=40,
        smoke=True,
        output_dir=out_dir,
        enable_gpu=False,
        use_mlflow=False,
    )

    assert len(cells_1) == 8  # none + class_weights + 3 smotenc + 3 ctgan
    assert len(summary_1) == 8
    assert md_path.exists()
    assert (out_dir / "benchmark_v1_cells.csv").exists()
    assert (out_dir / "benchmark_v1_summary.csv").exists()

    md_text = md_path.read_text(encoding="utf-8")
    assert "ddof=1" in md_text
    assert "not a mathematical guarantee of privacy" in md_text
    assert "Option A Privacy Audit Summary" in md_text

    # Resume check: cell JSON files should already exist and retain identical mtimes.
    cell_files = sorted((out_dir / "cells").glob("*.json"))
    assert len(cell_files) == 8
    mtimes_before = {p.name: p.stat().st_mtime_ns for p in cell_files}

    cells_2, _, _ = run_benchmark(
        methods=("none", "class_weights", "smotenc", "ctgan"),
        ratios=(0.5, 1.0, 2.0),
        seeds=(42,),
        n_trials=2,
        ctgan_epochs=2,
        ctgan_batch_size=40,
        smoke=True,
        output_dir=out_dir,
        enable_gpu=False,
        use_mlflow=False,
    )
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in cell_files}
    assert mtimes_before == mtimes_after
    assert len(cells_2) == 8


def test_build_summary_computes_paired_lift() -> None:
    records = [
        {"cell_key": "none", "method": "none", "ratio": None, "seed": 42, "pr_auc": 0.40, "f1": 0.40,
         "recall_at_p50": 0.50, "test_precision_p50": 0.35, "recall_at_p80": None, "test_precision_p80": None,
         "pre_filter_sanity_pass_rate": None, "dcr_in_time_share": None, "dcr_later_share": None,
         "dcr_exact_match_rate": None, "dcr_memorization_flag": None},
        {"cell_key": "none", "method": "none", "ratio": None, "seed": 100, "pr_auc": 0.50, "f1": 0.45,
         "recall_at_p50": 0.52, "test_precision_p50": 0.36, "recall_at_p80": None, "test_precision_p80": None,
         "pre_filter_sanity_pass_rate": None, "dcr_in_time_share": None, "dcr_later_share": None,
         "dcr_exact_match_rate": None, "dcr_memorization_flag": None},
        {"cell_key": "ctgan_1x", "method": "ctgan", "ratio": 1.0, "seed": 42, "pr_auc": 0.45, "f1": 0.42,
         "recall_at_p50": 0.51, "test_precision_p50": 0.34, "recall_at_p80": 0.25, "test_precision_p80": 0.70,
         "pre_filter_sanity_pass_rate": 1.0, "dcr_in_time_share": 0.52, "dcr_later_share": 0.71,
         "dcr_exact_match_rate": 0.0, "dcr_memorization_flag": False},
        {"cell_key": "ctgan_1x", "method": "ctgan", "ratio": 1.0, "seed": 100, "pr_auc": 0.55, "f1": 0.47,
         "recall_at_p50": 0.53, "test_precision_p50": 0.35, "recall_at_p80": 0.27, "test_precision_p80": 0.72,
         "pre_filter_sanity_pass_rate": 1.0, "dcr_in_time_share": 0.54, "dcr_later_share": 0.73,
         "dcr_exact_match_rate": 0.0, "dcr_memorization_flag": False},
    ]
    _, summary_df, md = _build_summary(records, privacy_records={})
    row_ctgan = summary_df.loc[summary_df["cell"] == "ctgan_1x"].iloc[0]
    assert row_ctgan["pr_auc_lift_vs_none_mean"] == pytest.approx(0.05)
    assert row_ctgan["pr_auc_lift_vs_none_std"] == pytest.approx(0.0)
    assert "NA" in md  # none has unreachable/NA P80
