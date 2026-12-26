"""Main CLI runner for the multi-seed V1 synthetic fraud benchmark (Phase 1.5).

Runs:
  - none (raw train)
  - class_weights (fixed scale_pos_weight = n_neg / n_pos)
  - smotenc (ratios 0.5x, 1.0x, 2.0x)
  - ctgan (ratios 0.5x, 1.0x, 2.0x; trained once per seed on 100% train fraud with nested slices)

Plus Option A DCR privacy audit per seed (dedicated 85/15 split of train-period fraud for the
in-time control, plus later-period val+test control).

Usage:
    python -m src.run_benchmark --smoke
    python -m src.run_benchmark --methods none,class_weights,smotenc,ctgan --ratios 0.5,1.0,2.0 --seeds 42,100,2024 --trials 25
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    AUGMENTATION_RATIOS,
    BENCHMARK_DIR,
    CTGAN_BATCH_SIZE,
    CTGAN_DISCRIMINATOR_DIM,
    CTGAN_EPOCHS,
    CTGAN_GENERATOR_DIM,
    CTGAN_LOG_TRANSFORM_COLS,
    CTGAN_PAC,
    DCR_FLAG_THRESHOLD,
    DCR_REPEATS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_DIR,
    MLFLOW_TRACKING_URI,
    N_TRIALS,
    PRIVACY_IN_TIME_HOLDOUT,
    PROCESSED_DIR,
    SCHEMA_PATH,
    SEEDS,
    TARGET_COL,
)
from src.data_pipeline.loader import chronological_split, make_fixture
from src.data_pipeline.preprocessor import FraudPreprocessor
from src.evaluation.privacy import DCR_DISCLAIMER, dual_control_dcr_report, split_in_time_control
from src.evaluation.sanity import pass_rate
from src.models.classical import prepare_classical_train
from src.models.classifiers import get_feature_columns, tune_and_evaluate_xgb
from src.models.generators.base import sample_valid, slice_nested_ratios
from src.models.generators.sdv_models import CTGANGenerator, extract_fraud_train_features
from utils.logger import get_logger

logger = get_logger(__name__)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "no_git"


def _config_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:10]


def _encode_readable_features(
    df: pd.DataFrame,
    cols_schema: dict[str, dict[str, Any]],
    feature_cols: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Convert readable feature frame (e.g., synthetic fraud) to classifier-ready ordinal codes."""
    out = df[feature_cols].copy().reset_index(drop=True)
    for col in categorical_features:
        cats = cols_schema[col]["categories"]
        mapping = {str(cat): idx for idx, cat in enumerate(cats)}
        unknown_code = len(cats)
        out[col] = out[col].astype(str).map(mapping).fillna(unknown_code).astype("int32")
    for col in feature_cols:
        if col not in categorical_features and out[col].dtype != np.float32:
            out[col] = out[col].astype("float32")
    return out


def _log_mlflow_cell(
    enabled: bool,
    tracking_uri: str,
    tracking_dir: Path,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    if not enabled:
        return
    try:
        import mlflow

        tracking_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            numeric_metrics = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, bool)
                and np.isfinite(float(v))
            }
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)
    except Exception as exc:
        logger.warning("MLflow logging failed for %s: %s", run_name, exc)


def _cell_key(method: str, ratio: float | None) -> str:
    return method if ratio is None else f"{method}_{ratio:g}x"


def _fmt_mean_std(values: list[float | None]) -> str:
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return "NA"
    if len(clean) == 1:
        return f"{clean[0]:.4f}"
    return f"{np.mean(clean):.4f} ± {np.std(clean, ddof=1):.4f}"


def _build_summary(
    cell_records: list[dict[str, Any]],
    privacy_records: dict[int, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    cells_df = pd.DataFrame(cell_records)

    # Compute paired lift vs no-resampling per seed.
    none_by_seed = {
        int(r["seed"]): float(r["pr_auc"])
        for r in cell_records
        if r["method"] == "none" and r.get("pr_auc") is not None
    }
    lift_col = []
    for r in cell_records:
        base = none_by_seed.get(int(r["seed"]))
        val = r.get("pr_auc")
        lift_col.append(None if (base is None or val is None) else float(val) - base)
    cells_df["pr_auc_lift_vs_none"] = lift_col

    summary_rows: list[dict[str, Any]] = []
    order = []
    seen = set()
    for r in cell_records:
        ck = r["cell_key"]
        if ck not in seen:
            seen.add(ck)
            order.append(ck)

    metric_keys = (
        "pr_auc",
        "pr_auc_lift_vs_none",
        "f1",
        "recall_at_p50",
        "test_precision_p50",
        "recall_at_p80",
        "test_precision_p80",
        "pre_filter_sanity_pass_rate",
        "dcr_in_time_share",
        "dcr_later_share",
        "dcr_exact_match_rate",
    )

    for ck in order:
        sub = cells_df.loc[cells_df["cell_key"] == ck]
        row: dict[str, Any] = {
            "cell": ck,
            "method": sub["method"].iloc[0],
            "ratio": sub["ratio"].iloc[0],
            "n_seeds": int(len(sub)),
        }
        for mk in metric_keys:
            vals = sub[mk].tolist() if mk in sub.columns else []
            clean = [float(v) for v in vals if pd.notna(v) and np.isfinite(float(v))]
            row[f"{mk}_mean"] = float(np.mean(clean)) if clean else None
            row[f"{mk}_std"] = float(np.std(clean, ddof=1)) if len(clean) >= 2 else None
            row[f"{mk}_fmt"] = _fmt_mean_std(vals)
        if "dcr_memorization_flag" in sub.columns and sub["dcr_memorization_flag"].notna().any():
            row["dcr_flag_count"] = int(sum(1 for v in sub["dcr_memorization_flag"].tolist() if v is True))
        else:
            row["dcr_flag_count"] = None
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    lines = [
        "# V1 Synthetic Fraud Benchmark Results",
        "",
        "Metrics reported as `mean ± std` (`ddof=1`) across seeds. "
        "All thresholds and Optuna tuning use real `val` only; `test` is untouched.",
        "",
        "> **Interpretation note:** With 3 seeds, differences smaller than the spread are inconclusive. "
        "Seeds do not capture uncertainty from the single chronological test period.",
        "",
        "> **Privacy note:** " + DCR_DISCLAIMER,
        "",
        "| Method | Seeds | PR-AUC | Lift vs `none` | F1 (val thr) | R@P50 (Test Prec) | R@P80 (Test Prec) | Pre-filter Sanity | DCR In-Time Share | DCR Later Share | Exact Match |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary_df.iterrows():
        rp50 = f"{r['recall_at_p50_fmt']} ({r['test_precision_p50_fmt']})"
        rp80 = f"{r['recall_at_p80_fmt']} ({r['test_precision_p80_fmt']})"
        lines.append(
            f"| `{r['cell']}` | {r['n_seeds']} | {r['pr_auc_fmt']} | {r['pr_auc_lift_vs_none_fmt']} "
            f"| {r['f1_fmt']} | {rp50} | {rp80} | {r['pre_filter_sanity_pass_rate_fmt']} "
            f"| {r['dcr_in_time_share_fmt']} | {r['dcr_later_share_fmt']} | {r['dcr_exact_match_rate_fmt']} |"
        )

    if privacy_records:
        lines.extend(
            [
                "",
                "## Option A Privacy Audit Summary (85/15 In-Time Control per Seed)",
                "",
                "| Seed | In-Time Share | In-Time Flag (>0.60) | Later Share | Exact Match | Ref Size (In-Time / Later) |",
                "|---:|---:|---|---:|---:|---:|",
            ]
        )
        for seed in sorted(privacy_records):
            pr = privacy_records[seed]
            it = pr["in_time_control"]
            lt = pr["later_period_control"]
            lines.append(
                f"| {seed} | {it['share_closer_to_members']:.4f} | `{it['memorization_flag']}` "
                f"| {lt['share_closer_to_members']:.4f} | {it['exact_match_rate']:.4f} "
                f"| {it['reference_size']} / {lt['reference_size']} |"
            )

    md = "\n".join(lines) + "\n"
    return cells_df, summary_df, md


def _load_dataset(smoke: bool) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if smoke:
        logger.info("Smoke mode: generating synthetic fixture (n=2000, seed=0).")
        df = make_fixture(n=2000, seed=0)
        tr_raw, va_raw, te_raw = chronological_split(df)
        prep = FraudPreprocessor().fit(tr_raw)
        tr_read = prep.transform(tr_raw)
        va_read = prep.transform(va_raw)
        te_read = prep.transform(te_raw)
        return (
            prep.schema_,
            tr_read,
            va_read,
            te_read,
            prep.encode(tr_read),
            prep.encode(va_read),
            prep.encode(te_read),
        )

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    tr_read = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va_read = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    te_read = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    tr_enc = pd.read_parquet(PROCESSED_DIR / "train_encoded.parquet")
    va_enc = pd.read_parquet(PROCESSED_DIR / "val_encoded.parquet")
    te_enc = pd.read_parquet(PROCESSED_DIR / "test_encoded.parquet")
    return schema, tr_read, va_read, te_read, tr_enc, va_enc, te_enc


def _get_or_train_ctgan_pool(
    fraud_train: pd.DataFrame,
    schema: dict[str, Any],
    seed: int,
    max_ratio: float,
    epochs: int,
    batch_size: int,
    enable_gpu: bool,
    cache_dir: Path,
    cfg_hash: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Train CTGAN once per seed (or resume from cached pool) and sample max_ratio * n_fraud valid rows."""
    pool_path = cache_dir / f"ctgan_pool_seed{seed}_{cfg_hash}.parquet"
    meta_path = cache_dir / f"ctgan_pool_seed{seed}_{cfg_hash}.json"
    if pool_path.exists() and meta_path.exists():
        logger.info("Resuming cached CTGAN pool for seed=%d from %s", seed, pool_path.name)
        return pd.read_parquet(pool_path), json.loads(meta_path.read_text(encoding="utf-8"))

    n_needed = int(round(max_ratio * len(fraud_train)))
    logger.info(
        "Training utility CTGAN (100%% train fraud=%d rows, seed=%d, epochs=%d, batch_size=%d, gpu=%s)...",
        len(fraud_train), seed, epochs, batch_size, enable_gpu,
    )
    gen = CTGANGenerator(
        epochs=epochs,
        batch_size=batch_size,
        pac=CTGAN_PAC,
        generator_dim=CTGAN_GENERATOR_DIM,
        discriminator_dim=CTGAN_DISCRIMINATOR_DIM,
        enable_gpu=enable_gpu,
        log_transform_cols=CTGAN_LOG_TRANSFORM_COLS,
    )
    gen.fit(fraud_train, schema, seed=seed)
    valid_pool, sample_stats = sample_valid(gen, n=n_needed, schema=schema)

    cache_dir.mkdir(parents=True, exist_ok=True)
    valid_pool.to_parquet(pool_path, index=False)
    gen_meta = {
        "seed": int(seed),
        "n_train_fraud": int(len(fraud_train)),
        "max_ratio": float(max_ratio),
        "epochs": int(epochs),
        "batch_size": int(gen.effective_batch_size_),
        "fit_time_sec": float(gen.fit_time_sec_),
        "peak_vram_mb": gen.peak_vram_mb_,
        "pre_filter_sanity_pass_rate": float(sample_stats["pre_filter_pass_rate"]),
        "initial_pass_rate": float(sample_stats["initial_pass_rate"]),
        "violations": sample_stats["violations"],
        "rounds": int(sample_stats["rounds"]),
    }
    meta_path.write_text(json.dumps(gen_meta, indent=2), encoding="utf-8")
    logger.info(
        "CTGAN utility fit done (seed=%d): fit=%.1fs vram=%sMB pre_filter_sanity=%.4f",
        seed,
        gen.fit_time_sec_,
        f"{gen.peak_vram_mb_:.1f}" if gen.peak_vram_mb_ is not None else "CPU",
        sample_stats["pre_filter_pass_rate"],
    )
    return valid_pool, gen_meta


def _get_or_run_ctgan_privacy(
    fraud_all: pd.DataFrame,
    later_fraud: pd.DataFrame,
    schema: dict[str, Any],
    seed: int,
    epochs: int,
    batch_size: int,
    enable_gpu: bool,
    cache_dir: Path,
    cfg_hash: str,
    max_dcr_synth: int = 1000,
) -> dict[str, Any]:
    """Option A privacy diagnostic: dedicated 85/15 split of train fraud for in-time DCR control."""
    priv_path = cache_dir / f"ctgan_privacy_seed{seed}_{cfg_hash}.json"
    if priv_path.exists():
        logger.info("Resuming cached Option A DCR privacy audit for seed=%d from %s", seed, priv_path.name)
        return json.loads(priv_path.read_text(encoding="utf-8"))

    members, in_time_ctrl = split_in_time_control(
        fraud_all, holdout_frac=PRIVACY_IN_TIME_HOLDOUT, seed=seed
    )
    n_synth = min(int(max_dcr_synth), len(members))
    logger.info(
        "Running Option A CTGAN privacy fit (seed=%d, members=%d, in_time=%d, later=%d, n_synth=%d)...",
        seed, len(members), len(in_time_ctrl), len(later_fraud), n_synth,
    )
    gen = CTGANGenerator(
        epochs=epochs,
        batch_size=batch_size,
        pac=CTGAN_PAC,
        generator_dim=CTGAN_GENERATOR_DIM,
        discriminator_dim=CTGAN_DISCRIMINATOR_DIM,
        enable_gpu=enable_gpu,
        log_transform_cols=CTGAN_LOG_TRANSFORM_COLS,
    )
    gen.fit(members, schema, seed=seed)
    synth_raw = gen.sample(n_synth)
    raw_sanity = pass_rate(synth_raw, schema)

    num_cols = schema["meta"]["numeric_features"]
    cat_cols = schema["meta"]["categorical_features"]
    report = dual_control_dcr_report(
        synth=synth_raw,
        members=members,
        in_time_control=in_time_ctrl,
        later_control=later_fraud,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        seed=seed,
        repeats=DCR_REPEATS,
        flag_threshold=DCR_FLAG_THRESHOLD,
    )
    report["seed"] = int(seed)
    report["pre_filter_sanity_pass_rate"] = float(raw_sanity)
    report["fit_time_sec"] = float(gen.fit_time_sec_)
    report["peak_vram_mb"] = gen.peak_vram_mb_
    cache_dir.mkdir(parents=True, exist_ok=True)
    priv_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Option A DCR done (seed=%d): in_time_share=%.4f flag=%s later_share=%.4f exact_match=%.4f",
        seed,
        report["in_time_control"]["share_closer_to_members"],
        report["in_time_control"]["memorization_flag"],
        report["later_period_control"]["share_closer_to_members"],
        report["in_time_control"]["exact_match_rate"],
    )
    return report


def run_benchmark(
    methods: tuple[str, ...] = ("none", "class_weights", "smotenc", "ctgan"),
    ratios: tuple[float, ...] = AUGMENTATION_RATIOS,
    seeds: tuple[int, ...] = SEEDS,
    n_trials: int = N_TRIALS,
    ctgan_epochs: int = CTGAN_EPOCHS,
    ctgan_batch_size: int = CTGAN_BATCH_SIZE,
    smoke: bool = False,
    output_dir: Path | None = None,
    enable_gpu: bool | None = None,
    use_mlflow: bool = True,
    max_dcr_synth: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    import torch

    if smoke:
        seeds = (seeds[0],)
        n_trials = min(int(n_trials), 2)
        ctgan_epochs = min(int(ctgan_epochs), 2)
        max_dcr_synth = min(int(max_dcr_synth), 40)
        out_dir = output_dir or (BENCHMARK_DIR / "smoke")
        use_gpu = False if enable_gpu is None else bool(enable_gpu)
    else:
        out_dir = output_dir or BENCHMARK_DIR
        use_gpu = torch.cuda.is_available() if enable_gpu is None else bool(enable_gpu)

    cells_dir = out_dir / "cells"
    cache_dir = out_dir / "cache"
    cells_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    commit = _git_commit()
    schema, tr_read, va_read, te_read, tr_enc, va_enc, te_enc = _load_dataset(smoke=smoke)
    cols_schema = schema["columns"]
    cat_cols = schema["meta"]["categorical_features"]
    feat_cols = get_feature_columns(tr_enc)

    fraud_all = extract_fraud_train_features(tr_read)
    later_fraud = pd.concat(
        [extract_fraud_train_features(va_read), extract_fraud_train_features(te_read)],
        ignore_index=True,
    )

    base_cfg = {
        "classifier": "xgboost",
        "n_trials": int(n_trials),
        "ctgan_epochs": int(ctgan_epochs),
        "ctgan_batch_size": int(ctgan_batch_size),
        "ctgan_pac": CTGAN_PAC,
        "ctgan_log_cols": list(CTGAN_LOG_TRANSFORM_COLS),
        "privacy_holdout": PRIVACY_IN_TIME_HOLDOUT,
        "n_features": len(feat_cols),
        "smoke": bool(smoke),
    }
    cfg_hash = _config_hash(base_cfg)
    logger.info(
        "Starting V1 benchmark (config_hash=%s, git=%s, methods=%s, ratios=%s, seeds=%s, trials=%d, ctgan_epochs=%d, bs=%d, gpu=%s, out=%s)",
        cfg_hash, commit, methods, ratios, seeds, n_trials, ctgan_epochs, ctgan_batch_size, use_gpu, out_dir,
    )

    plan: list[tuple[str, float | None]] = []
    for m in methods:
        ml = m.lower()
        if ml in ("none", "class_weights"):
            plan.append((ml, None))
        elif ml in ("smote", "smotenc"):
            for r in ratios:
                plan.append(("smotenc", float(r)))
        elif ml == "ctgan":
            for r in ratios:
                plan.append(("ctgan", float(r)))
        else:
            raise ValueError(f"Unknown V1 method '{m}'. Expected none, class_weights, smotenc, or ctgan.")

    cell_records: list[dict[str, Any]] = []
    privacy_records: dict[int, dict[str, Any]] = {}

    for seed in seeds:
        ctgan_slices: dict[float, pd.DataFrame] = {}
        ctgan_gen_meta: dict[str, Any] | None = None
        ctgan_priv: dict[str, Any] | None = None

        if any(m == "ctgan" for m, _ in plan):
            ctgan_ratios = tuple(sorted({r for m, r in plan if m == "ctgan" and r is not None}))
            max_r = max(ctgan_ratios)
            pool, ctgan_gen_meta = _get_or_train_ctgan_pool(
                fraud_train=fraud_all,
                schema=schema,
                seed=int(seed),
                max_ratio=max_r,
                epochs=ctgan_epochs,
                batch_size=ctgan_batch_size,
                enable_gpu=use_gpu,
                cache_dir=cache_dir,
                cfg_hash=cfg_hash,
            )
            ctgan_slices = slice_nested_ratios(pool, n_train_fraud=len(fraud_all), ratios=ctgan_ratios)
            ctgan_priv = _get_or_run_ctgan_privacy(
                fraud_all=fraud_all,
                later_fraud=later_fraud,
                schema=schema,
                seed=int(seed),
                epochs=ctgan_epochs,
                batch_size=ctgan_batch_size,
                enable_gpu=use_gpu,
                cache_dir=cache_dir,
                cfg_hash=cfg_hash,
                max_dcr_synth=max_dcr_synth,
            )
            privacy_records[int(seed)] = ctgan_priv

        for method, ratio in plan:
            ck = _cell_key(method, ratio)
            cell_path = cells_dir / f"{ck}_seed{seed}_{cfg_hash}.json"
            if cell_path.exists():
                record = json.loads(cell_path.read_text(encoding="utf-8"))
                logger.info("Skipping completed cell %s (seed=%d): PR-AUC=%.4f", ck, seed, record["pr_auc"])
                cell_records.append(record)
                continue

            t0 = time.perf_counter()
            if method in ("none", "class_weights", "smotenc"):
                X_tr, y_tr, spw = prepare_classical_train(
                    method,
                    tr_enc[feat_cols],
                    tr_enc[TARGET_COL],
                    seed=int(seed),
                    ratio=ratio,
                    categorical_features=cat_cols,
                )
                extra_sanity = None
                extra_priv = {}
            else:
                assert ratio is not None and ctgan_gen_meta is not None and ctgan_priv is not None
                synth_slice = ctgan_slices[ratio]
                synth_enc = _encode_readable_features(synth_slice, cols_schema, feat_cols, cat_cols)
                X_tr = pd.concat([tr_enc[feat_cols], synth_enc], ignore_index=True)
                y_tr = np.concatenate(
                    [tr_enc[TARGET_COL].to_numpy(dtype="int8"), np.ones(len(synth_enc), dtype="int8")]
                )
                spw = 1.0
                extra_sanity = ctgan_gen_meta["pre_filter_sanity_pass_rate"]
                extra_priv = {
                    "dcr_in_time_share": ctgan_priv["in_time_control"]["share_closer_to_members"],
                    "dcr_later_share": ctgan_priv["later_period_control"]["share_closer_to_members"],
                    "dcr_exact_match_rate": ctgan_priv["in_time_control"]["exact_match_rate"],
                    "dcr_memorization_flag": ctgan_priv["in_time_control"]["memorization_flag"],
                }

            res = tune_and_evaluate_xgb(
                X_train=X_tr,
                y_train=y_tr,
                X_val=va_enc[feat_cols],
                y_val=va_enc[TARGET_COL],
                X_test=te_enc[feat_cols],
                y_test=te_enc[TARGET_COL],
                seed=int(seed),
                n_trials=int(n_trials),
                scale_pos_weight=spw,
                categorical_features=cat_cols,
                schema=schema,
                use_gpu=use_gpu,
            )
            elapsed = time.perf_counter() - t0

            record: dict[str, Any] = {
                "cell_key": ck,
                "method": method,
                "ratio": ratio,
                "seed": int(seed),
                "config_hash": cfg_hash,
                "git_commit": commit,
                "n_trials": int(n_trials),
                "n_train_rows": int(len(X_tr)),
                "scale_pos_weight": float(spw),
                "best_iteration": int(res.best_iteration),
                "elapsed_sec": float(elapsed),
                "pre_filter_sanity_pass_rate": extra_sanity,
                "dcr_in_time_share": extra_priv.get("dcr_in_time_share"),
                "dcr_later_share": extra_priv.get("dcr_later_share"),
                "dcr_exact_match_rate": extra_priv.get("dcr_exact_match_rate"),
                "dcr_memorization_flag": extra_priv.get("dcr_memorization_flag"),
                **res.metrics,
                "best_params": res.best_params,
            }
            cell_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            cell_records.append(record)

            _log_mlflow_cell(
                enabled=use_mlflow,
                tracking_uri=MLFLOW_TRACKING_URI,
                tracking_dir=MLFLOW_TRACKING_DIR,
                experiment_name=f"{MLFLOW_EXPERIMENT_NAME}-smoke" if smoke else MLFLOW_EXPERIMENT_NAME,
                run_name=f"{ck}_seed{seed}_{cfg_hash}",
                params={
                    **base_cfg,
                    "method": method,
                    "ratio": ratio,
                    "seed": int(seed),
                    "git_commit": commit,
                    "config_hash": cfg_hash,
                    "scale_pos_weight": round(spw, 4),
                    "best_iteration": res.best_iteration,
                },
                metrics={
                    **res.metrics,
                    "elapsed_sec": elapsed,
                    **({"pre_filter_sanity_pass_rate": extra_sanity} if extra_sanity is not None else {}),
                    **{k: v for k, v in extra_priv.items() if isinstance(v, (int, float))},
                },
            )

            logger.info(
                "Cell done: %-16s seed=%d time=%.1fs val_ap=%.4f test_pr_auc=%.4f f1=%.4f r@p50=%s r@p80=%s",
                ck,
                seed,
                elapsed,
                record["val_pr_auc"],
                record["pr_auc"],
                record["f1"],
                f"{record['recall_at_p50']:.4f}" if record["recall_at_p50"] is not None else "NA",
                f"{record['recall_at_p80']:.4f}" if record["recall_at_p80"] is not None else "NA",
            )

    cells_df, summary_df, md = _build_summary(cell_records, privacy_records)
    cells_csv = out_dir / "benchmark_v1_cells.csv"
    summary_csv = out_dir / "benchmark_v1_summary.csv"
    results_md = out_dir / "benchmark_v1_results.md"

    cells_df.to_csv(cells_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    results_md.write_text(md, encoding="utf-8")

    logger.info("Saved benchmark outputs:\n  - %s\n  - %s\n  - %s", cells_csv, summary_csv, results_md)
    logger.info("\n%s", md)
    return cells_df, summary_df, results_md


def _parse_csv_str(raw: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


def _parse_csv_floats(raw: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in raw.split(",") if x.strip())


def _parse_csv_ints(raw: str) -> tuple[int, ...]:
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-seed V1 synthetic fraud benchmark.")
    parser.add_argument("--methods", type=str, default="none,class_weights,smotenc,ctgan")
    parser.add_argument("--ratios", type=str, default=",".join(str(r) for r in AUGMENTATION_RATIOS))
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--epochs", type=int, default=CTGAN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=CTGAN_BATCH_SIZE)
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test on synthetic fixture.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging.")
    args = parser.parse_args()

    run_benchmark(
        methods=_parse_csv_str(args.methods),
        ratios=_parse_csv_floats(args.ratios),
        seeds=_parse_csv_ints(args.seeds),
        n_trials=args.trials,
        ctgan_epochs=args.epochs,
        ctgan_batch_size=args.batch_size,
        smoke=args.smoke,
        output_dir=args.output_dir,
        use_mlflow=not args.no_mlflow,
    )


if __name__ == "__main__":
    main()
