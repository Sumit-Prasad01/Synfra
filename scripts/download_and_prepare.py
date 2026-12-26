"""Download IEEE-CIS train CSVs from Kaggle, run chronological split & preprocessing, and verify.

Usage:
    python scripts/download_and_prepare.py                  # download (if missing), preprocess, verify
    python scripts/download_and_prepare.py --skip-download  # use existing CSVs in data/raw/
    python scripts/download_and_prepare.py --force          # re-download even if CSVs exist
    python scripts/download_and_prepare.py --fixture        # smoke-test on synthetic fixture (no Kaggle)

Only ``train_transaction.csv`` and ``train_identity.csv`` are extracted and used.
Kaggle's unlabeled ``test_*.csv`` files are intentionally ignored.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    KAGGLE_COMPETITION,
    PROCESSED_DIR,
    RAW_DIR,
    SPLIT_FRACTIONS,
    TRAIN_IDENTITY_PATH,
    TRAIN_TRANSACTION_PATH,
)
from src.data_pipeline.loader import (
    chronological_split,
    load_ieee_cis,
    make_fixture,
    split_summary,
)
from src.data_pipeline.preprocessor import run_pipeline
from utils.logger import get_logger

logger = get_logger(__name__)

ENV_PATH = PROJECT_ROOT / ".env"
REQUIRED_TRAIN_FILES = ("train_transaction.csv", "train_identity.csv")


def _load_env_credentials() -> dict[str, str]:
    """Load environment variables from .env (if present) without logging secret values."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)
        logger.info("Loaded environment variables from %s", ENV_PATH)
    else:
        logger.warning("No .env file found at %s; relying on existing environment/Kaggle config.", ENV_PATH)

    if os.environ.get("KAGGLE_API_TOKEN"):
        logger.info("KAGGLE_API_TOKEN is set.")
    else:
        logger.warning("KAGGLE_API_TOKEN is not set in the environment.")
    return os.environ.copy()


def _find_kaggle_executable() -> str | None:
    """Locate the kaggle CLI in the active Python environment first, then PATH."""
    scripts_dir = Path(sys.executable).resolve().parent
    for name in ("kaggle.exe", "kaggle"):
        candidate = scripts_dir / name
        if candidate.exists():
            return str(candidate)
    return shutil.which("kaggle")


def _log_kaggle_help(reason: str) -> None:
    logger.error("Could not download IEEE-CIS data: %s", reason)
    logger.info(
        "To download automatically:\n"
        "  1. Install the Kaggle package:  pip install kaggle\n"
        "  2. Accept the competition rules at:\n"
        "       https://www.kaggle.com/competitions/%s/rules\n"
        "  3. Add KAGGLE_API_TOKEN=<your_token> to %s (or configure ~/.kaggle/access_token).\n"
        "Or download manually and place ONLY these two files in data/raw/:\n"
        "  - data/raw/train_transaction.csv\n"
        "  - data/raw/train_identity.csv\n"
        "Then re-run with:  python scripts/download_and_prepare.py --skip-download",
        KAGGLE_COMPETITION,
        ENV_PATH,
    )


def download_ieee_cis(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    """Download and extract only train_transaction.csv and train_identity.csv."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    tx_path = raw_dir / "train_transaction.csv"
    id_path = raw_dir / "train_identity.csv"

    if tx_path.exists() and id_path.exists() and not force:
        logger.info("Found existing raw files in %s; skipping download.", raw_dir)
        return

    env = _load_env_credentials()
    if not env.get("KAGGLE_API_TOKEN") and not (Path.home() / ".kaggle" / "access_token").exists():
        logger.warning("Neither KAGGLE_API_TOKEN nor ~/.kaggle/access_token was found.")

    kaggle_exe = _find_kaggle_executable()
    if kaggle_exe is None:
        _log_kaggle_help("`kaggle` CLI not found in current environment or PATH.")
        sys.exit(1)

    logger.info("Downloading '%s' into %s ...", KAGGLE_COMPETITION, raw_dir)
    cmd = [
        kaggle_exe,
        "competitions",
        "download",
        "-c",
        KAGGLE_COMPETITION,
        "-p",
        str(raw_dir),
    ]
    if force:
        cmd.append("--force")

    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        _log_kaggle_help(f"kaggle CLI exited with code {proc.returncode}.")
        sys.exit(proc.returncode)

    zip_path = raw_dir / f"{KAGGLE_COMPETITION}.zip"
    if zip_path.exists():
        logger.info(
            "Extracting %s from %s (ignoring test_*.csv)...",
            REQUIRED_TRAIN_FILES,
            zip_path.name,
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            available = set(zf.namelist())
            for member in REQUIRED_TRAIN_FILES:
                if member not in available:
                    _log_kaggle_help(f"Expected '{member}' not found inside {zip_path.name}.")
                    sys.exit(1)
                zf.extract(member, path=raw_dir)
        logger.info("Extraction complete. You may delete %s to save disk space if desired.", zip_path.name)
    elif not (tx_path.exists() and id_path.exists()):
        _log_kaggle_help(f"Download completed but expected CSVs were not found in {raw_dir}.")
        sys.exit(1)


def _verify_outputs(out_dir: Path) -> None:
    import pandas as pd
    from scripts.verify_splits import check as verify_splits_check

    for label, suffix in (("readable", ""), ("encoded", "_encoded")):
        tr = pd.read_parquet(out_dir / f"train{suffix}.parquet")
        va = pd.read_parquet(out_dir / f"val{suffix}.parquet")
        te = pd.read_parquet(out_dir / f"test{suffix}.parquet")
        logger.info("--- verify_splits (%s) ---", label)
        errors = verify_splits_check(tr, va, te)
        if errors:
            logger.error("Split verification failed (%s): %s", label, "; ".join(errors))
            sys.exit(1)
        logger.info("verify_splits (%s): OK", label)


def _log_report(summary: dict, prep) -> None:
    logger.info("=== Split Summary ===")
    logger.info(
        "%-8s %10s %10s %8s %9s %12s %12s",
        "Split", "Rows", "Actual %", "Fraud", "Fraud %", "Min DT", "Max DT",
    )
    for name in ("train", "val", "test"):
        s = summary[name]
        logger.info(
            "%-8s %10s %9.2f%% %8s %8.4f%% %12s %12s",
            name,
            f"{s['rows']:,}",
            100 * s["fraction"],
            f"{s['fraud_count']:,}",
            100 * s["fraud_rate"],
            f"{s['min_dt']:,}",
            f"{s['max_dt']:,}",
        )

    rep = prep.selection_report_
    logger.info("=== Feature Selection Summary (Train Only, Seed 42) ===")
    logger.info(
        "Selected features: %d (numeric=%d, categorical=%d, missing_indicators=%d)",
        len(prep.selected_features_),
        len(prep.numeric_features_),
        len(prep.categorical_features_),
        len(prep.missing_indicator_cols_),
    )
    logger.info(
        "Core surviving: %d, V surviving: %d",
        rep["n_core_surviving"],
        rep["n_v_surviving"],
    )
    logger.info(
        "Dropped (> %.0f%% missing): %d columns",
        100 * rep["missing_threshold"],
        len(rep["dropped_high_missing"]),
    )
    logger.info("Dropped (constant): %d columns", len(rep["dropped_constant"]))
    logger.info(
        "Skipped near-duplicate V cols (|corr| > %.2f): %d",
        rep["corr_threshold"],
        len(rep["corr_skipped"]),
    )
    for entry in rep["corr_skipped"][:15]:
        logger.info(
            "  - %s (|corr|=%.4f with %s, gain=%.2f)",
            entry["column"],
            entry["abs_corr"],
            entry["correlated_with"],
            entry["lgbm_gain"],
        )
    if len(rep["corr_skipped"]) > 15:
        logger.info("  ... and %d more (see schema.json)", len(rep["corr_skipped"]) - 15)

    logger.info("Selected features: %s", ", ".join(prep.selected_features_))
    if rep["selected_v_gains"]:
        logger.info("Selected V* features (LightGBM gain on train):")
        for col, gain in rep["selected_v_gains"].items():
            logger.info("  - %s: %.4f", col, gain)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download IEEE-CIS and prepare Phase 1.1 splits.")
    parser.add_argument("--skip-download", action="store_true", help="Skip Kaggle download step.")
    parser.add_argument("--force", action="store_true", help="Re-download raw data even if present.")
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="Run pipeline on synthetic fixture (writes to data/processed/fixture_smoke/ unless --output-dir set).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory for processed parquets and schema.json.",
    )
    args = parser.parse_args()

    if args.fixture:
        out_dir = args.output_dir or (PROCESSED_DIR / "fixture_smoke")
        logger.info("Running Phase 1.1 pipeline on synthetic fixture -> %s", out_dir)
        df = make_fixture(n=2000, seed=0)
    else:
        out_dir = args.output_dir or PROCESSED_DIR
        if not args.skip_download:
            download_ieee_cis(RAW_DIR, force=args.force)
        logger.info("Loading IEEE-CIS train CSVs from %s ...", RAW_DIR)
        df = load_ieee_cis(TRAIN_TRANSACTION_PATH, TRAIN_IDENTITY_PATH, downcast=True)

    logger.info(
        "Loaded shape=%s, dtypes: TransactionID=%s, TransactionDT=%s, isFraud=%s",
        df.shape,
        df["TransactionID"].dtype,
        df["TransactionDT"].dtype,
        df["isFraud"].dtype,
    )

    train_raw, val_raw, test_raw = chronological_split(df, fractions=SPLIT_FRACTIONS)
    import gc
    del df
    gc.collect()
    summary = split_summary(train_raw, val_raw, test_raw)

    logger.info("Fitting preprocessor on train only and writing outputs to %s ...", out_dir)
    prep, _, _ = run_pipeline(train_raw, val_raw, test_raw, output_dir=out_dir)

    _log_report(summary, prep)
    _verify_outputs(out_dir)
    logger.info("Done. Wrote processed splits and schema.json to %s", out_dir)


if __name__ == "__main__":
    main()
