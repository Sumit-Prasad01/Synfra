"""Version 2 benchmark runner (Phases 2.1 - 2.4): TVAE, TabDDPM, Fidelity, TSTR, and MIA.

Reuses cached V1 pools/privacy JSONs from ``data/synthetic/benchmark_v1/`` when available,
logs everything via ``utils/logger.py`` and local SQLite MLflow (``mlruns/mlflow.db``), and
caches every cell, generator pool, fidelity report, TSTR run, and privacy audit for crash resume.

Usage:
    python -m src.run_benchmark_v2 --smoke
    python -m src.run_benchmark_v2 --generators ctgan,tvae,tabddpm --seeds 42
    python -m src.run_benchmark_v2 --generators ctgan,tvae,tabddpm --seeds 42,100,2024 --components aug,fidelity,mia,tstr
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
    MLFLOW_TRACKING_DIR,
    MLFLOW_TRACKING_URI,
    N_TRIALS,
    PRIVACY_IN_TIME_HOLDOUT,
    PROCESSED_DIR,
    SCHEMA_PATH,
    SEEDS,
    SYNTHETIC_DIR,
    TABDDPM_BATCH_SIZE,
    TABDDPM_DROPOUT,
    TABDDPM_EPOCHS,
    TABDDPM_HIDDEN_DIMS,
    TABDDPM_LOG_TRANSFORM_COLS,
    TABDDPM_LR,
    TABDDPM_STEPS,
    TABDDPM_TIME_DIM,
    TABDDPM_WEIGHT_DECAY,
    TARGET_COL,
    TSTR_LEGIT_SUBSAMPLE,
    TVAE_BATCH_SIZE,
    TVAE_COMPRESS_DIMS,
    TVAE_DECOMPRESS_DIMS,
    TVAE_EMBEDDING_DIM,
    TVAE_EPOCHS,
    TVAE_LOG_TRANSFORM_COLS,
    TVAE_LOSS_FACTOR,
)
from src.data_pipeline.loader import chronological_split, make_fixture
from src.data_pipeline.preprocessor import FraudPreprocessor
from src.evaluation.fidelity import fidelity_report
from src.evaluation.privacy import (
    DCR_DISCLAIMER,
    MIA_INTERPRETATION_NOTE,
    MIA_THREAT_MODEL,
    dual_control_dcr_report,
    dual_control_mia_report,
    split_in_time_control,
)
from src.evaluation.sanity import pass_rate
from src.evaluation.utility import (
    assemble_tstr_train,
    encode_readable_features,
    evaluate_tstr,
)
from src.models.classifiers import get_feature_columns, tune_and_evaluate_xgb
from src.models.generators.base import BaseGenerator, sample_valid, slice_nested_ratios
from src.models.generators.sdv_models import (
    CTGANGenerator,
    TVAEGenerator,
    extract_fraud_train_features,
    extract_legit_train_features,
)
from src.models.generators.tabddpm import TabDDPMGenerator
from utils.logger import get_logger

logger = get_logger(__name__)

V2_BENCHMARK_DIR = SYNTHETIC_DIR / "benchmark_v2"
V2_MLFLOW_EXPERIMENT = "synfra-ieee-cis-v2"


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


def _hash_dict(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


def _fmt_mean_std(values: list[float | None]) -> str:
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not clean:
        return "NA"
    if len(clean) == 1:
        return f"{clean[0]:.4f}"
    return f"{np.mean(clean):.4f} ± {np.std(clean, ddof=1):.4f}"


def _log_mlflow(enabled: bool, experiment_name: str, run_name: str, params: dict[str, Any], metrics: dict[str, Any]) -> None:
    if not enabled:
        return
    try:
        import mlflow

        MLFLOW_TRACKING_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v) for k, v in params.items()})
            num_m = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float, np.integer, np.floating))
                and not isinstance(v, bool)
                and np.isfinite(float(v))
            }
            if num_m:
                mlflow.log_metrics(num_m)
    except Exception as exc:
        logger.warning("MLflow logging failed for %s: %s", run_name, exc)


def _make_generator(name: str, smoke: bool, enable_gpu: bool, epochs_override: int | None = None) -> BaseGenerator:
    key = name.lower()
    if key == "ctgan":
        return CTGANGenerator(
            epochs=2 if smoke else (epochs_override or CTGAN_EPOCHS),
            batch_size=40 if smoke else CTGAN_BATCH_SIZE,
            pac=CTGAN_PAC,
            generator_dim=(64, 64) if smoke else CTGAN_GENERATOR_DIM,
            discriminator_dim=(64, 64) if smoke else CTGAN_DISCRIMINATOR_DIM,
            enable_gpu=enable_gpu,
            log_transform_cols=CTGAN_LOG_TRANSFORM_COLS,
        )
    if key == "tvae":
        return TVAEGenerator(
            epochs=2 if smoke else (epochs_override or TVAE_EPOCHS),
            batch_size=40 if smoke else TVAE_BATCH_SIZE,
            embedding_dim=64 if smoke else TVAE_EMBEDDING_DIM,
            compress_dims=(64, 64) if smoke else TVAE_COMPRESS_DIMS,
            decompress_dims=(64, 64) if smoke else TVAE_DECOMPRESS_DIMS,
            loss_factor=TVAE_LOSS_FACTOR,
            enable_gpu=enable_gpu,
            log_transform_cols=TVAE_LOG_TRANSFORM_COLS,
        )
    if key == "tabddpm":
        return TabDDPMGenerator(
            num_timesteps=20 if smoke else TABDDPM_STEPS,
            epochs=3 if smoke else (epochs_override or TABDDPM_EPOCHS),
            batch_size=32 if smoke else TABDDPM_BATCH_SIZE,
            lr=TABDDPM_LR,
            weight_decay=TABDDPM_WEIGHT_DECAY,
            hidden_dims=(64, 64) if smoke else TABDDPM_HIDDEN_DIMS,
            dropout=TABDDPM_DROPOUT,
            time_dim=32 if smoke else TABDDPM_TIME_DIM,
            enable_gpu=enable_gpu,
            log_transform_cols=TABDDPM_LOG_TRANSFORM_COLS,
            sample_batch_size=64 if smoke else 4096,
        )
    raise ValueError(f"Unknown generator '{name}'. Expected ctgan, tvae, or tabddpm.")


def _load_dataset(smoke: bool):
    if smoke:
        logger.info("Smoke mode: generating synthetic fixture (n=2000, seed=0).")
        df = make_fixture(n=2000, seed=0)
        tr_raw, va_raw, te_raw = chronological_split(df)
        prep = FraudPreprocessor().fit(tr_raw)
        tr_r, va_r, te_r = prep.transform(tr_raw), prep.transform(va_raw), prep.transform(te_raw)
        return prep.schema_, tr_r, va_r, te_r, prep.encode(tr_r), prep.encode(va_r), prep.encode(te_r)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    tr_r = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    va_r = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    te_r = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    tr_e = pd.read_parquet(PROCESSED_DIR / "train_encoded.parquet")
    va_e = pd.read_parquet(PROCESSED_DIR / "val_encoded.parquet")
    te_e = pd.read_parquet(PROCESSED_DIR / "test_encoded.parquet")
    return schema, tr_r, va_r, te_r, tr_e, va_e, te_e


def _load_v1_none_by_seed(smoke: bool) -> dict[int, float]:
    """Load real V1 `none` baseline PR-AUC per seed for TRTR & paired lift comparisons."""
    if smoke:
        return {}
    csv_path = BENCHMARK_DIR / "benchmark_v1_cells.csv"
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    sub = df.loc[df["method"] == "none"]
    return {int(r["seed"]): float(r["pr_auc"]) for _, r in sub.iterrows()}


def _find_existing_v1_ctgan_pool(seed: int, smoke: bool) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    if smoke:
        return None
    cache = BENCHMARK_DIR / "cache"
    matches = sorted(cache.glob(f"ctgan_pool_seed{seed}_ba465b6e4e.parquet"))
    if not matches:
        return None
    pq = matches[0]
    js = pq.with_suffix(".json")
    if not js.exists():
        return None
    logger.info("Reusing V1 cached CTGAN pool for seed=%d: %s", seed, pq.name)
    return pd.read_parquet(pq), json.loads(js.read_text(encoding="utf-8"))


def _get_or_fit_fraud_pool(
    gen_name: str,
    fraud_train: pd.DataFrame,
    schema: dict[str, Any],
    seed: int,
    max_ratio: float,
    smoke: bool,
    enable_gpu: bool,
    cache_dir: Path,
    gen_hash: str,
    epochs_override: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if gen_name == "ctgan" and epochs_override is None:
        v1_hit = _find_existing_v1_ctgan_pool(seed, smoke=smoke)
        if v1_hit is not None:
            return v1_hit

    pq = cache_dir / f"{gen_name}_fraud_pool_seed{seed}_{gen_hash}.parquet"
    js = pq.with_suffix(".json")
    if pq.exists() and js.exists():
        logger.info("Resuming cached %s fraud pool for seed=%d (%s)", gen_name, seed, pq.name)
        return pd.read_parquet(pq), json.loads(js.read_text(encoding="utf-8"))

    n_needed = int(round(max_ratio * len(fraud_train)))
    gen = _make_generator(gen_name, smoke=smoke, enable_gpu=enable_gpu, epochs_override=epochs_override)
    logger.info("Fitting %s fraud generator (rows=%d, seed=%d, gpu=%s)...", gen_name, len(fraud_train), seed, enable_gpu)
    gen.fit(fraud_train, schema, seed=seed)
    valid_pool, sstats = sample_valid(gen, n=n_needed, schema=schema)

    cache_dir.mkdir(parents=True, exist_ok=True)
    valid_pool.to_parquet(pq, index=False)
    meta = {
        "generator": gen_name,
        "seed": int(seed),
        "n_train_fraud": int(len(fraud_train)),
        "max_ratio": float(max_ratio),
        "fit_time_sec": float(gen.fit_time_sec_),
        "peak_vram_mb": gen.peak_vram_mb_,
        "pre_filter_sanity_pass_rate": float(sstats["pre_filter_pass_rate"]),
        "initial_pass_rate": float(sstats["initial_pass_rate"]),
        "violations": sstats["violations"],
        "rounds": int(sstats["rounds"]),
    }
    js.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "%s fraud pool ready (seed=%d): fit=%.1fs vram=%sMB pre_filter_sanity=%.4f",
        gen_name,
        seed,
        meta["fit_time_sec"],
        f"{meta['peak_vram_mb']:.1f}" if meta["peak_vram_mb"] is not None else "CPU",
        meta["pre_filter_sanity_pass_rate"],
    )
    return valid_pool, meta


def _get_or_run_privacy_v2(
    gen_name: str,
    fraud_all: pd.DataFrame,
    later_fraud: pd.DataFrame,
    schema: dict[str, Any],
    seed: int,
    smoke: bool,
    enable_gpu: bool,
    cache_dir: Path,
    gen_hash: str,
    max_synth: int,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Option A 85/15 split running both DCR and black-box distance MIA (in-time primary + later secondary)."""
    priv_path = cache_dir / f"{gen_name}_privacy_v2_seed{seed}_{gen_hash}.json"
    if priv_path.exists():
        logger.info("Resuming cached %s V2 privacy (DCR+MIA) for seed=%d", gen_name, seed)
        return json.loads(priv_path.read_text(encoding="utf-8"))

    members, in_time = split_in_time_control(fraud_all, holdout_frac=PRIVACY_IN_TIME_HOLDOUT, seed=seed)
    n_synth = min(int(max_synth), len(members))
    gen = _make_generator(gen_name, smoke=smoke, enable_gpu=enable_gpu, epochs_override=epochs_override)
    logger.info(
        "Fitting Option A %s privacy model (seed=%d, members=%d, in_time=%d, later=%d, n_synth=%d)...",
        gen_name, seed, len(members), len(in_time), len(later_fraud), n_synth,
    )
    gen.fit(members, schema, seed=seed)
    synth_raw = gen.sample(n_synth)
    raw_sanity = pass_rate(synth_raw, schema)

    num_cols = schema["meta"]["numeric_features"]
    cat_cols = schema["meta"]["categorical_features"]
    dcr = dual_control_dcr_report(
        synth=synth_raw,
        members=members,
        in_time_control=in_time,
        later_control=later_fraud,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        seed=seed,
        repeats=DCR_REPEATS,
        flag_threshold=DCR_FLAG_THRESHOLD,
    )
    mia = dual_control_mia_report(
        synth=synth_raw,
        members=members,
        in_time_control=in_time,
        later_control=later_fraud,
        numeric_cols=num_cols,
        categorical_cols=cat_cols,
        seed=seed,
        repeats=DCR_REPEATS,
    )
    out = {
        "generator": gen_name,
        "seed": int(seed),
        "pre_filter_sanity_pass_rate": float(raw_sanity),
        "fit_time_sec": float(gen.fit_time_sec_),
        "peak_vram_mb": gen.peak_vram_mb_,
        "dcr": dcr,
        "mia": mia,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    priv_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info(
        "%s privacy V2 done (seed=%d): dcr_in_time=%.4f (flag=%s) mia_in_time_auc=%.4f mia_later_auc=%.4f",
        gen_name,
        seed,
        dcr["in_time_control"]["share_closer_to_members"],
        dcr["in_time_control"]["memorization_flag"],
        mia["in_time_control_primary"]["mia_roc_auc_mean"],
        mia["later_period_control_secondary"]["mia_roc_auc_mean"],
    )
    return out


def run_benchmark_v2(
    generators: tuple[str, ...] = ("ctgan", "tvae", "tabddpm"),
    ratios: tuple[float, ...] = AUGMENTATION_RATIOS,
    seeds: tuple[int, ...] = SEEDS,
    components: tuple[str, ...] = ("aug", "fidelity", "mia", "tstr"),
    n_trials: int = N_TRIALS,
    legit_subsample: int = TSTR_LEGIT_SUBSAMPLE,
    smoke: bool = False,
    output_dir: Path | None = None,
    enable_gpu: bool | None = None,
    use_mlflow: bool = True,
    epochs_override: int | None = None,
) -> dict[str, Path]:
    import torch

    if smoke:
        seeds = (seeds[0],)
        n_trials = min(int(n_trials), 2)
        legit_subsample = 300
        out_dir = output_dir or (V2_BENCHMARK_DIR / "smoke")
        use_gpu = False if enable_gpu is None else bool(enable_gpu)
        max_dcr_synth = 40
        max_c2st_per_class = 40
    else:
        out_dir = output_dir or V2_BENCHMARK_DIR
        use_gpu = torch.cuda.is_available() if enable_gpu is None else bool(enable_gpu)
        max_dcr_synth = 1000
        max_c2st_per_class = 8675

    cells_dir = out_dir / "cells"
    cache_dir = out_dir / "cache"
    cells_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    commit = _git_commit()
    schema, tr_read, va_read, te_read, tr_enc, va_enc, te_enc = _load_dataset(smoke=smoke)
    cols_schema = schema["columns"]
    num_cols = schema["meta"]["numeric_features"]
    cat_cols = schema["meta"]["categorical_features"]
    feat_cols = get_feature_columns(tr_enc)
    fraud_all = extract_fraud_train_features(tr_read)
    later_fraud = pd.concat(
        [extract_fraud_train_features(va_read), extract_fraud_train_features(te_read)],
        ignore_index=True,
    )
    real_fraud_rate = float(tr_read[TARGET_COL].mean())
    trtr_by_seed = _load_v1_none_by_seed(smoke=smoke)

    comp_set = {c.lower() for c in components}
    exp_name = f"{V2_MLFLOW_EXPERIMENT}-smoke" if smoke else V2_MLFLOW_EXPERIMENT
    logger.info(
        "Starting V2 benchmark (git=%s, generators=%s, ratios=%s, seeds=%s, components=%s, trials=%d, gpu=%s, out=%s)",
        commit, generators, ratios, seeds, sorted(comp_set), n_trials, use_gpu, out_dir,
    )

    aug_records: list[dict[str, Any]] = []
    fidelity_records: list[dict[str, Any]] = []
    privacy_records: list[dict[str, Any]] = []
    tstr_records: list[dict[str, Any]] = []

    for gen_name in generators:
        g_key = gen_name.lower()
        gen_hash = _hash_dict(
            {
                "generator": g_key,
                "smoke": smoke,
                "epochs_override": epochs_override,
                "ctgan_bs": CTGAN_BATCH_SIZE,
                "tvae_bs": TVAE_BATCH_SIZE,
                "tabddpm_steps": TABDDPM_STEPS,
                "tabddpm_epochs": TABDDPM_EPOCHS,
                "n_trials": n_trials,
                "legit_subsample": legit_subsample,
            }
        )

        for seed in seeds:
            pool_df = None
            pool_meta = None
            if comp_set & {"aug", "fidelity", "tstr"}:
                pool_df, pool_meta = _get_or_fit_fraud_pool(
                    gen_name=g_key,
                    fraud_train=fraud_all,
                    schema=schema,
                    seed=int(seed),
                    max_ratio=max(ratios),
                    smoke=smoke,
                    enable_gpu=use_gpu,
                    cache_dir=cache_dir,
                    gen_hash=gen_hash,
                    epochs_override=epochs_override,
                )

            # Phase 2.2: Fidelity + Drift Floor
            if "fidelity" in comp_set and pool_df is not None:
                fid_path = cache_dir / f"{g_key}_fidelity_seed{seed}_{gen_hash}.json"
                if fid_path.exists():
                    fid = json.loads(fid_path.read_text(encoding="utf-8"))
                    logger.info("Resuming cached %s fidelity for seed=%d", g_key, seed)
                else:
                    logger.info("Computing Phase 2.2 fidelity (+ drift floor) for %s seed=%d...", g_key, seed)
                    fid = fidelity_report(
                        real_train_fraud=fraud_all,
                        real_later_fraud=later_fraud,
                        synth_fraud=pool_df,
                        numeric_cols=num_cols,
                        categorical_cols=cat_cols,
                        seed=int(seed),
                        n_splits=5,
                        max_per_class=max_c2st_per_class,
                    )
                    fid["generator"] = g_key
                    fid["seed"] = int(seed)
                    fid_path.write_text(json.dumps(fid, indent=2), encoding="utf-8")
                    sv = fid["synth_vs_later"]
                    df_fl = fid["drift_floor_train_vs_later"]
                    logger.info(
                        "%s fidelity (seed=%d): KS=%.4f (floor %.4f) W=%.4f (floor %.4f) TVD=%.4f (floor %.4f) CorrMAE=%.4f (floor %.4f) C2ST=%.4f (floor %.4f)",
                        g_key, seed,
                        sv["mean_ks"], df_fl["mean_ks"],
                        sv["mean_wasserstein_norm"], df_fl["mean_wasserstein_norm"],
                        sv["mean_tvd"], df_fl["mean_tvd"],
                        sv["corr_mae"], df_fl["corr_mae"],
                        sv["c2st_roc_auc_mean"], df_fl["c2st_roc_auc_mean"],
                    )
                    _log_mlflow(
                        use_mlflow, exp_name, f"fidelity_{g_key}_seed{seed}_{gen_hash}",
                        {"phase": "2.2_fidelity", "generator": g_key, "seed": seed, "git_commit": commit},
                        {
                            "fid_mean_ks": sv["mean_ks"],
                            "fid_mean_w_norm": sv["mean_wasserstein_norm"],
                            "fid_mean_tvd": sv["mean_tvd"],
                            "fid_corr_mae": sv["corr_mae"],
                            "fid_c2st_auc": sv["c2st_roc_auc_mean"],
                            "floor_mean_ks": df_fl["mean_ks"],
                            "floor_c2st_auc": df_fl["c2st_roc_auc_mean"],
                        },
                    )
                fidelity_records.append(fid)

            # Phase 2.4: Option A DCR + Black-box Distance MIA
            if "mia" in comp_set:
                priv = _get_or_run_privacy_v2(
                    gen_name=g_key,
                    fraud_all=fraud_all,
                    later_fraud=later_fraud,
                    schema=schema,
                    seed=int(seed),
                    smoke=smoke,
                    enable_gpu=use_gpu,
                    cache_dir=cache_dir,
                    gen_hash=gen_hash,
                    max_synth=max_dcr_synth,
                    epochs_override=epochs_override,
                )
                privacy_records.append(priv)
                _log_mlflow(
                    use_mlflow, exp_name, f"privacy_{g_key}_seed{seed}_{gen_hash}",
                    {"phase": "2.4_privacy", "generator": g_key, "seed": seed, "git_commit": commit},
                    {
                        "dcr_in_time_share": priv["dcr"]["in_time_control"]["share_closer_to_members"],
                        "dcr_later_share": priv["dcr"]["later_period_control"]["share_closer_to_members"],
                        "dcr_exact_match": priv["dcr"]["in_time_control"]["exact_match_rate"],
                        "mia_in_time_auc": priv["mia"]["in_time_control_primary"]["mia_roc_auc_mean"],
                        "mia_later_auc": priv["mia"]["later_period_control_secondary"]["mia_roc_auc_mean"],
                    },
                )

            # Phase 2.1: Augmentation benchmark (nested ratios)
            if "aug" in comp_set and pool_df is not None and pool_meta is not None:
                slices = slice_nested_ratios(pool_df, n_train_fraud=len(fraud_all), ratios=ratios)
                for r in ratios:
                    r = float(r)
                    ck = f"{g_key}_{r:g}x"
                    cell_path = cells_dir / f"aug_{ck}_seed{seed}_{gen_hash}.json"
                    if cell_path.exists():
                        rec = json.loads(cell_path.read_text(encoding="utf-8"))
                        logger.info("Skipping completed %s (seed=%d): PR-AUC=%.4f", ck, seed, rec["pr_auc"])
                        aug_records.append(rec)
                        continue
                    t0 = time.perf_counter()
                    synth_enc = encode_readable_features(slices[r], cols_schema, feat_cols, cat_cols)
                    X_tr = pd.concat([tr_enc[feat_cols], synth_enc], ignore_index=True)
                    y_tr = np.concatenate(
                        [tr_enc[TARGET_COL].to_numpy(dtype="int8"), np.ones(len(synth_enc), dtype="int8")]
                    )
                    res = tune_and_evaluate_xgb(
                        X_tr, y_tr, va_enc[feat_cols], va_enc[TARGET_COL], te_enc[feat_cols], te_enc[TARGET_COL],
                        seed=int(seed), n_trials=int(n_trials), scale_pos_weight=1.0,
                        categorical_features=cat_cols, schema=schema, use_gpu=use_gpu,
                    )
                    elapsed = time.perf_counter() - t0
                    base_pr = trtr_by_seed.get(int(seed))
                    rec = {
                        "cell_key": ck,
                        "generator": g_key,
                        "ratio": r,
                        "seed": int(seed),
                        "git_commit": commit,
                        "gen_hash": gen_hash,
                        "n_trials": int(n_trials),
                        "best_iteration": int(res.best_iteration),
                        "elapsed_sec": float(elapsed),
                        "pre_filter_sanity_pass_rate": float(pool_meta["pre_filter_sanity_pass_rate"]),
                        "pr_auc_lift_vs_none": None if base_pr is None else float(res.metrics["pr_auc"] - base_pr),
                        **res.metrics,
                    }
                    cell_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    aug_records.append(rec)
                    _log_mlflow(
                        use_mlflow, exp_name, f"aug_{ck}_seed{seed}_{gen_hash}",
                        {"phase": "2.1_aug", "generator": g_key, "ratio": r, "seed": seed, "n_trials": n_trials, "git_commit": commit},
                        {**res.metrics, "pre_filter_sanity_pass_rate": rec["pre_filter_sanity_pass_rate"]},
                    )
                    logger.info(
                        "Aug done: %-16s seed=%d time=%.1fs val_ap=%.4f test_pr_auc=%.4f f1=%.4f r@p50=%s r@p80=%s",
                        ck, seed, elapsed, rec["val_pr_auc"], rec["pr_auc"], rec["f1"],
                        f"{rec['recall_at_p50']:.4f}" if rec["recall_at_p50"] is not None else "NA",
                        f"{rec['recall_at_p80']:.4f}" if rec["recall_at_p80"] is not None else "NA",
                    )

            # Phase 2.3: TSTR (synthetic legitimate + synthetic fraud)
            if "tstr" in comp_set and pool_df is not None:
                tstr_path = cells_dir / f"tstr_{g_key}_seed{seed}_{gen_hash}.json"
                if tstr_path.exists():
                    trec = json.loads(tstr_path.read_text(encoding="utf-8"))
                    logger.info("Skipping completed TSTR %s (seed=%d): PR-AUC=%.4f", g_key, seed, trec["pr_auc"])
                    tstr_records.append(trec)
                else:
                    legit_real = extract_legit_train_features(tr_read, subsample=legit_subsample, seed=int(seed))
                    legit_pq = cache_dir / f"{g_key}_legit_pool_seed{seed}_{gen_hash}.parquet"
                    if legit_pq.exists():
                        synth_legit = pd.read_parquet(legit_pq)
                        legit_fit_sec = 0.0
                    else:
                        legit_gen = _make_generator(g_key, smoke=smoke, enable_gpu=use_gpu, epochs_override=epochs_override)
                        logger.info(
                            "Fitting %s legit generator for TSTR (rows=%d, seed=%d)...",
                            g_key, len(legit_real), seed,
                        )
                        legit_gen.fit(legit_real, schema, seed=int(seed))
                        synth_legit, _ = sample_valid(legit_gen, n=len(legit_real), schema=schema)
                        synth_legit.to_parquet(legit_pq, index=False)
                        legit_fit_sec = float(legit_gen.fit_time_sec_)

                    X_syn, y_syn = assemble_tstr_train(
                        synth_legit_readable=synth_legit,
                        synth_fraud_readable=pool_df,
                        schema=schema,
                        feature_cols=feat_cols,
                        categorical_features=cat_cols,
                        target_fraud_rate=real_fraud_rate,
                        seed=int(seed),
                    )
                    _, tsum = evaluate_tstr(
                        X_synth_train=X_syn,
                        y_synth_train=y_syn,
                        X_real_val=va_enc[feat_cols],
                        y_real_val=va_enc[TARGET_COL],
                        X_real_test=te_enc[feat_cols],
                        y_real_test=te_enc[TARGET_COL],
                        seed=int(seed),
                        n_trials=int(n_trials),
                        categorical_features=cat_cols,
                        schema=schema,
                        use_gpu=use_gpu,
                        trtr_pr_auc=trtr_by_seed.get(int(seed)),
                    )
                    trec = {
                        "generator": g_key,
                        "seed": int(seed),
                        "legit_subsample": int(len(legit_real)),
                        "legit_fit_sec": legit_fit_sec,
                        "git_commit": commit,
                        **tsum,
                    }
                    tstr_path.write_text(json.dumps(trec, indent=2), encoding="utf-8")
                    tstr_records.append(trec)
                    _log_mlflow(
                        use_mlflow, exp_name, f"tstr_{g_key}_seed{seed}_{gen_hash}",
                        {"phase": "2.3_tstr", "generator": g_key, "seed": seed, "legit_subsample": len(legit_real), "val_is_real": True},
                        {k: v for k, v in trec.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                    )
                    logger.info(
                        "TSTR done: %s seed=%d synth_rows=%d test_pr_auc=%.4f (TRTR=%s) f1=%.4f",
                        g_key, seed, trec["n_synth_rows"], trec["pr_auc"],
                        f"{trec['trtr_pr_auc']:.4f}" if trec["trtr_pr_auc"] is not None else "NA",
                        trec["f1"],
                    )

    written: dict[str, Path] = {}
    if aug_records:
        written.update(_write_aug_report(out_dir, aug_records))
    if fidelity_records:
        written.update(_write_fidelity_report(out_dir, fidelity_records))
    if privacy_records:
        written.update(_write_privacy_report(out_dir, privacy_records))
    if tstr_records:
        written.update(_write_tstr_report(out_dir, tstr_records))
    return written


def _write_aug_report(out_dir: Path, records: list[dict[str, Any]]) -> dict[str, Path]:
    df = pd.DataFrame(records)
    csv_path = out_dir / "v2_augmentation_cells.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# V2 Augmentation Benchmark (Phase 2.1)",
        "",
        "Metrics reported as `mean ± std` (`ddof=1`) across seeds. All tuning and thresholds use real `val` only.",
        "",
        "| Cell | Seeds | PR-AUC | Lift vs V1 `none` | F1 (val thr) | R@P50 (Test Prec) | R@P80 (Test Prec) | Pre-filter Sanity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ck in dict.fromkeys(r["cell_key"] for r in records):
        sub = df.loc[df["cell_key"] == ck]
        lines.append(
            f"| `{ck}` | {len(sub)} | {_fmt_mean_std(sub['pr_auc'].tolist())} "
            f"| {_fmt_mean_std(sub['pr_auc_lift_vs_none'].tolist())} "
            f"| {_fmt_mean_std(sub['f1'].tolist())} "
            f"| {_fmt_mean_std(sub['recall_at_p50'].tolist())} ({_fmt_mean_std(sub['test_precision_p50'].tolist())}) "
            f"| {_fmt_mean_std(sub['recall_at_p80'].tolist())} ({_fmt_mean_std(sub['test_precision_p80'].tolist())}) "
            f"| {_fmt_mean_std(sub['pre_filter_sanity_pass_rate'].tolist())} |"
        )
    md_path = out_dir / "v2_augmentation_results.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"aug_csv": csv_path, "aug_md": md_path}


def _write_fidelity_report(out_dir: Path, records: list[dict[str, Any]]) -> dict[str, Path]:
    rows = []
    for r in records:
        sv = r["synth_vs_later"]
        fl = r["drift_floor_train_vs_later"]
        rows.append(
            {
                "generator": r["generator"],
                "seed": r["seed"],
                "mean_ks": sv["mean_ks"],
                "floor_ks": fl["mean_ks"],
                "mean_w_norm": sv["mean_wasserstein_norm"],
                "floor_w_norm": fl["mean_wasserstein_norm"],
                "mean_tvd": sv["mean_tvd"],
                "floor_tvd": fl["mean_tvd"],
                "corr_mae": sv["corr_mae"],
                "floor_corr_mae": fl["corr_mae"],
                "c2st_auc": sv["c2st_roc_auc_mean"],
                "floor_c2st_auc": fl["c2st_roc_auc_mean"],
            }
        )
    df = pd.DataFrame(rows)
    csv_path = out_dir / "v2_fidelity.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# V2 Statistical Fidelity Report (Phase 2.2)",
        "",
        "Compared against held-out later-period fraud (`val+test`). Always judge against the **drift floor** (`real train` vs `real later`), not 0.0 / 0.50.",
        "",
        "| Generator | Mean KS | Mean Norm. W | Mean TVD | Corr MAE | C2ST ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
        f"| *Drift Floor (`real train vs later`)* | {_fmt_mean_std(df['floor_ks'].tolist())} | {_fmt_mean_std(df['floor_w_norm'].tolist())} | {_fmt_mean_std(df['floor_tvd'].tolist())} | {_fmt_mean_std(df['floor_corr_mae'].tolist())} | {_fmt_mean_std(df['floor_c2st_auc'].tolist())} |",
    ]
    for g in dict.fromkeys(r["generator"] for r in records):
        sub = df.loc[df["generator"] == g]
        lines.append(
            f"| `{g}` | {_fmt_mean_std(sub['mean_ks'].tolist())} "
            f"| {_fmt_mean_std(sub['mean_w_norm'].tolist())} "
            f"| {_fmt_mean_std(sub['mean_tvd'].tolist())} "
            f"| {_fmt_mean_std(sub['corr_mae'].tolist())} "
            f"| {_fmt_mean_std(sub['c2st_auc'].tolist())} |"
        )
    md_path = out_dir / "v2_fidelity_results.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"fidelity_csv": csv_path, "fidelity_md": md_path}


def _write_privacy_report(out_dir: Path, records: list[dict[str, Any]]) -> dict[str, Path]:
    rows = []
    for r in records:
        rows.append(
            {
                "generator": r["generator"],
                "seed": r["seed"],
                "dcr_in_time_share": r["dcr"]["in_time_control"]["share_closer_to_members"],
                "dcr_in_time_flag": r["dcr"]["in_time_control"]["memorization_flag"],
                "dcr_later_share": r["dcr"]["later_period_control"]["share_closer_to_members"],
                "dcr_exact_match": r["dcr"]["in_time_control"]["exact_match_rate"],
                "mia_in_time_auc": r["mia"]["in_time_control_primary"]["mia_roc_auc_mean"],
                "mia_later_auc": r["mia"]["later_period_control_secondary"]["mia_roc_auc_mean"],
            }
        )
    df = pd.DataFrame(rows)
    csv_path = out_dir / "v2_privacy.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# V2 Privacy Audit: DCR & Distance-Based MIA (Phase 2.4)",
        "",
        f"> **MIA Threat Model:** {MIA_THREAT_MODEL}",
        "",
        f"> **Interpretation:** {MIA_INTERPRETATION_NOTE} {DCR_DISCLAIMER}",
        "",
        "| Generator | DCR In-Time Share | DCR Later Share | Exact Match | MIA AUC (In-Time, primary) | MIA AUC (Later, secondary) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in dict.fromkeys(r["generator"] for r in records):
        sub = df.loc[df["generator"] == g]
        lines.append(
            f"| `{g}` | {_fmt_mean_std(sub['dcr_in_time_share'].tolist())} "
            f"| {_fmt_mean_std(sub['dcr_later_share'].tolist())} "
            f"| {_fmt_mean_std(sub['dcr_exact_match'].tolist())} "
            f"| {_fmt_mean_std(sub['mia_in_time_auc'].tolist())} "
            f"| {_fmt_mean_std(sub['mia_later_auc'].tolist())} |"
        )
    md_path = out_dir / "v2_privacy_results.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"privacy_csv": csv_path, "privacy_md": md_path}


def _write_tstr_report(out_dir: Path, records: list[dict[str, Any]]) -> dict[str, Path]:
    df = pd.DataFrame(records)
    csv_path = out_dir / "v2_tstr.csv"
    df.to_csv(csv_path, index=False)

    lines = [
        "# V2 TSTR Utility Benchmark (Phase 2.3)",
        "",
        "Fully synthetic training set (both classes, matching real `train` fraud rate). **Note:** validation/early stopping and thresholding use **real `val`**, scored on untouched **real `test`**.",
        "",
        "| Generator | Legit Subsample | Seeds | TSTR PR-AUC | TRTR PR-AUC | Ratio (TSTR/TRTR) | TSTR F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in dict.fromkeys(r["generator"] for r in records):
        sub = df.loc[df["generator"] == g]
        lines.append(
            f"| `{g}` | {int(sub['legit_subsample'].iloc[0]):,} | {len(sub)} "
            f"| {_fmt_mean_std(sub['pr_auc'].tolist())} "
            f"| {_fmt_mean_std(sub['trtr_pr_auc'].tolist())} "
            f"| {_fmt_mean_std(sub['tstr_to_trtr_ratio'].tolist())} "
            f"| {_fmt_mean_std(sub['f1'].tolist())} |"
        )
    md_path = out_dir / "v2_tstr_results.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"tstr_csv": csv_path, "tstr_md": md_path}


def _parse_csv(raw: str, cast=str) -> tuple:
    return tuple(cast(x.strip()) for x in raw.split(",") if x.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 benchmark (TVAE, TabDDPM, Fidelity, TSTR, MIA).")
    parser.add_argument("--generators", type=str, default="ctgan,tvae,tabddpm")
    parser.add_argument("--ratios", type=str, default=",".join(str(r) for r in AUGMENTATION_RATIOS))
    parser.add_argument("--seeds", type=str, default=",".join(str(s) for s in SEEDS))
    parser.add_argument("--components", type=str, default="aug,fidelity,mia,tstr")
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--legit-subsample", type=int, default=TSTR_LEGIT_SUBSAMPLE)
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for generators.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    written = run_benchmark_v2(
        generators=_parse_csv(args.generators, str),
        ratios=_parse_csv(args.ratios, float),
        seeds=_parse_csv(args.seeds, int),
        components=_parse_csv(args.components, str),
        n_trials=args.trials,
        legit_subsample=args.legit_subsample,
        smoke=args.smoke,
        output_dir=args.output_dir,
        use_mlflow=not args.no_mlflow,
        epochs_override=args.epochs,
    )
    for k, p in written.items():
        logger.info("Wrote %s -> %s", k, p)


if __name__ == "__main__":
    main()
