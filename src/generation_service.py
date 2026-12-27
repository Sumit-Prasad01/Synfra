"""Reusable generation & evaluation orchestration layer for CLI and FastAPI (V3).

Keeps all ML/data/evaluation logic inside ``src/`` so ``api/`` remains a thin HTTP wrapper.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    BENCHMARK_DIR,
    CTGAN_BATCH_SIZE,
    CTGAN_EPOCHS,
    SCHEMA_PATH,
    SYNTHETIC_DIR,
    TABDDPM_BATCH_SIZE,
    TABDDPM_EPOCHS,
    TABDDPM_STEPS,
    TARGET_COL,
    TRAIN_PARQUET,
    TVAE_BATCH_SIZE,
    TVAE_EPOCHS,
)
from src.evaluation.report_generator import (
    BENCHMARK_V2_DIR,
    FIGURES_DIR,
    AuditReportResult,
    generate_audit_report,
)
from src.evaluation.sanity import pass_rate
from src.models.generators.base import (
    BaseGenerator,
    sample_valid,
    slice_nested_ratios,
)
from src.models.generators.sdv_models import (
    CTGANGenerator,
    TVAEGenerator,
    extract_fraud_train_features,
)
from src.models.generators.tabddpm import TabDDPMGenerator
from utils.logger import get_logger

logger = get_logger(__name__)


def _load_schema(schema_path: Path = SCHEMA_PATH) -> dict[str, Any]:
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Schema file not found at {schema_path}. Run Phase 1.1 data preparation first."
        )
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _find_cached_pool(generator: str, seed: int) -> tuple[Path | None, dict[str, Any]]:
    """Locate pre-computed V1/V2 fraud pool parquet + optional sidecar JSON for (generator, seed)."""
    gen = generator.lower()
    if gen == "ctgan":
        search_dir = BENCHMARK_DIR / "cache"
        pattern = f"ctgan_pool_seed{int(seed)}_*.parquet"
    elif gen in {"tvae", "tabddpm"}:
        search_dir = BENCHMARK_V2_DIR / "cache"
        pattern = f"{gen}_fraud_pool_seed{int(seed)}_*.parquet"
    else:
        return None, {}

    if not search_dir.exists():
        return None, {}

    candidates = sorted(search_dir.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    # Prefer canonical V1 hash if present for ctgan
    if gen == "ctgan":
        canonical = [p for p in candidates if "ba465b6e4e" in p.name]
        if canonical:
            candidates = canonical

    if not candidates:
        return None, {}

    pool_path = candidates[0]
    meta_path = pool_path.with_suffix(".json")
    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not parse cache metadata %s: %s", meta_path, exc)
    return pool_path, meta


def _find_cached_v2_metrics(generator: str, seed: int) -> dict[str, Any]:
    """Pull pre-computed V2 fidelity & privacy summary metrics for (generator, seed) if cached."""
    gen = generator.lower()
    cache_dir = BENCHMARK_V2_DIR / "cache"
    metrics: dict[str, Any] = {}
    if not cache_dir.exists():
        return metrics

    fid_matches = sorted(cache_dir.glob(f"{gen}_fidelity_seed{int(seed)}_*.json"))
    if fid_matches:
        try:
            fid_data = json.loads(fid_matches[0].read_text(encoding="utf-8"))
            svl = fid_data.get("synth_vs_later", {})
            floor = fid_data.get("real_drift_floor", {})
            if svl:
                metrics["mean_ks"] = svl.get("mean_ks")
                metrics["mean_wasserstein_norm"] = svl.get("mean_wasserstein_norm")
                metrics["mean_tvd"] = svl.get("mean_tvd")
                metrics["corr_mae"] = svl.get("corr_mae")
                metrics["c2st_roc_auc_mean"] = svl.get("c2st_roc_auc_mean")
            if floor:
                metrics["drift_floor_ks"] = floor.get("mean_ks")
                metrics["drift_floor_c2st_auc"] = floor.get("c2st_roc_auc_mean")
        except Exception as exc:
            logger.warning("Failed reading cached fidelity JSON %s: %s", fid_matches[0], exc)

    priv_matches = sorted(cache_dir.glob(f"{gen}_privacy_v2_seed{int(seed)}_*.json"))
    if priv_matches:
        try:
            priv_data = json.loads(priv_matches[0].read_text(encoding="utf-8"))
            dcr_in = priv_data.get("dcr", {}).get("in_time_control", {})
            mia_in = priv_data.get("mia", {}).get("in_time_control_primary", {})
            if dcr_in:
                metrics["dcr_in_time_share"] = dcr_in.get("share_closer_to_members")
                metrics["dcr_in_time_flag"] = dcr_in.get("memorization_flag")
                metrics["dcr_exact_match_rate"] = dcr_in.get("exact_match_rate")
            if mia_in:
                metrics["mia_in_time_auc"] = mia_in.get("mia_roc_auc_mean")
        except Exception as exc:
            logger.warning("Failed reading cached privacy JSON %s: %s", priv_matches[0], exc)

    return metrics


def _build_generator(generator_name: str, *, epochs_override: int | None = None) -> BaseGenerator:
    name = generator_name.lower()
    if name == "ctgan":
        return CTGANGenerator(
            epochs=epochs_override or CTGAN_EPOCHS,
            batch_size=CTGAN_BATCH_SIZE,
            enable_gpu=None,
        )
    if name == "tvae":
        return TVAEGenerator(
            epochs=epochs_override or TVAE_EPOCHS,
            batch_size=TVAE_BATCH_SIZE,
            enable_gpu=None,
        )
    if name == "tabddpm":
        return TabDDPMGenerator(
            n_steps=TABDDPM_STEPS,
            epochs=epochs_override or TABDDPM_EPOCHS,
            batch_size=TABDDPM_BATCH_SIZE,
            device=None,
        )
    raise ValueError(f"Unsupported generator: {generator_name!r}")


def _infer_n_train_fraud(train_parquet: Path = TRAIN_PARQUET) -> int:
    if not train_parquet.exists():
        raise FileNotFoundError(
            f"Processed training data not found at {train_parquet}. Run Phase 1.1 first."
        )
    y = pd.read_parquet(train_parquet, columns=[TARGET_COL])[TARGET_COL]
    return int((y == 1).sum())


def run_generation_job(
    *,
    job_id: str,
    generator: str,
    ratio: float,
    seed: int,
    output_dir: Path,
    force_retrain: bool = False,
    export_pdf: bool = True,
    train_parquet: Path = TRAIN_PARQUET,
    schema_path: Path = SCHEMA_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Generate synthetic fraud rows (from cache or live training) and build the audit report.

    Returns a JSON-serializable summary dict suitable for disk persistence and API status polling.
    """
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "synthetic_fraud.csv"

    gen_key = generator.lower()
    ratio_f = float(ratio)
    seed_i = int(seed)

    schema = _load_schema(schema_path)
    source_mode = "live_train"
    pre_filter_rate = float("nan")
    metrics: dict[str, Any] = {}
    synth_df: pd.DataFrame | None = None

    if not force_retrain:
        pool_path, pool_meta = _find_cached_pool(gen_key, seed_i)
        if pool_path is not None:
            pool_df = pd.read_parquet(pool_path)
            n_train_fraud = int(pool_meta.get("n_train_fraud", 0)) or (len(pool_df) // 2)
            needed = int(round(ratio_f * n_train_fraud))
            if len(pool_df) >= needed:
                slices = slice_nested_ratios(pool_df, n_train_fraud=n_train_fraud, ratios=(ratio_f,))
                synth_df = slices[ratio_f]
                source_mode = "cached_pool"
                stats_meta = pool_meta.get("sample_stats", {}) or {}
                pre_filter_rate = float(
                    pool_meta.get(
                        "pre_filter_pass_rate",
                        stats_meta.get("pre_filter_pass_rate", pass_rate(synth_df, schema)),
                    )
                )
                metrics.update(_find_cached_v2_metrics(gen_key, seed_i))
                metrics["cache_pool_file"] = pool_path.name
                logger.info(
                    "Job %s served from cached pool %s (%d rows, ratio=%.1fx)",
                    job_id,
                    pool_path.name,
                    len(synth_df),
                    ratio_f,
                )

    if synth_df is None:
        train_df = pd.read_parquet(train_parquet)
        fraud_train = extract_fraud_train_features(train_df, schema)
        n_target = int(round(ratio_f * len(fraud_train)))
        model = _build_generator(gen_key)
        logger.info(
            "Job %s live-training %s (seed=%d, n_fraud_train=%d, target_rows=%d)",
            job_id,
            gen_key,
            seed_i,
            len(fraud_train),
            n_target,
        )
        model.fit(fraud_train, schema=schema, seed=seed_i)
        synth_df, sample_stats = sample_valid(model, n=n_target, schema=schema)
        pre_filter_rate = float(sample_stats.get("pre_filter_pass_rate", float("nan")))
        metrics["violations_raw"] = sample_stats.get("violations", {})
        metrics["raw_sampled"] = sample_stats.get("raw_sampled")
        source_mode = "live_train"

    # Attach synthetic target label column for convenient downstream CSV use.
    out_df = synth_df.copy()
    if TARGET_COL not in out_df.columns:
        out_df[TARGET_COL] = 1
    out_df.to_csv(csv_path, index=False)

    post_filter_rate = float(pass_rate(synth_df, schema))
    metrics["n_rows"] = int(len(out_df))
    metrics["n_features"] = int(len(synth_df.columns))
    metrics["pre_filter_sanity_pass_rate"] = pre_filter_rate
    metrics["post_filter_sanity_pass_rate"] = post_filter_rate
    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 3)

    job_info = {
        "job_id": job_id,
        "generator": gen_key.upper(),
        "ratio": ratio_f,
        "seed": seed_i,
        "n_rows": int(len(out_df)),
        "pre_filter_pass_rate": pre_filter_rate,
        "source_mode": source_mode,
        "metrics": metrics,
    }
    report: AuditReportResult = generate_audit_report(
        output_dir=output_dir,
        basename="audit_report",
        title=f"Synfra Audit Report — {gen_key.upper()} ({ratio_f}x, seed={seed_i})",
        job_info=job_info,
        figures_dir=figures_dir,
        export_pdf=export_pdf,
    )

    return {
        "job_id": job_id,
        "generator": gen_key.upper(),
        "ratio": ratio_f,
        "seed": seed_i,
        "source_mode": source_mode,
        "n_rows": int(len(out_df)),
        "csv_path": str(csv_path),
        "html_report_path": str(report.html_path),
        "pdf_report_path": str(report.pdf_path) if report.pdf_path else None,
        "pdf_available": bool(report.pdf_available),
        "pdf_note": report.pdf_note,
        "metrics": metrics,
    }
