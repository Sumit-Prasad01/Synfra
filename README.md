# Synthetic Fraud Data Generator (IEEE-CIS, V1)

End-to-end, temporally evaluated pipeline for benchmarking synthetic tabular fraud generation (CTGAN, TVAE, TabDDPM) against classical imbalance techniques (class weights, SMOTE) on the IEEE-CIS Fraud Detection dataset.

> **Privacy disclaimer:** Empirical privacy metrics (DCR, MIA) only measure memorization risk against specific attacks. Do **not** claim DPDP, GDPR, or "anonymous/private" data compliance for outputs of this pipeline.

## Repository Layout (V1 — Phase 1.1 complete)

```text
data/                    # Excluded from git (Kaggle competition rules)
  raw/                   # train_transaction.csv & train_identity.csv
  processed/             # train/val/test.parquet, *_encoded.parquet, schema.json
  synthetic/             # Reserved for Phase 1.3+
scripts/
  download_and_prepare.py
  verify_splits.py
src/
  config.py
  data_pipeline/
    loader.py
    preprocessor.py
  models/generators/     # Reserved for Phases 1.2+
  evaluation/            # Reserved for Phases 1.3+
tests/
  test_data_pipeline.py
```

## Setup (Python 3.12 recommended)

Activate `.venv` and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(After confirming a working install, pin exact versions for reproducibility.)*

## Phase 1.1 Usage

1. Run unit & anti-leakage tests (no Kaggle data required):

```powershell
pytest tests/test_data_pipeline.py -v
```

2. Smoke-test the full pipeline + split verification on the synthetic fixture:

```powershell
python scripts/download_and_prepare.py --fixture
```

3. Download IEEE-CIS train CSVs from Kaggle (requires accepted rules & Kaggle API credentials), run chronological splitting + preprocessing, and verify splits:

```powershell
python scripts/download_and_prepare.py
```

If you placed `train_transaction.csv` and `train_identity.csv` manually in `data/raw/`, run:

```powershell
python scripts/download_and_prepare.py --skip-download
```

To verify splits directly:

```powershell
python scripts/verify_splits.py data/processed/train.parquet data/processed/val.parquet data/processed/test.parquet
```

## Deviations & Additions Beyond Plan / Skills

* **Near-duplicate `V*` correlation deduplication (train-only):** When filling up to 50 features using train-only LightGBM gain, any candidate `V` feature with `|correlation| > 0.95` (pairwise complete Pearson correlation on `train`) against an already-selected numeric feature is skipped and recorded in `schema.json` under `meta.corr_skipped`.
* **Fixed deterministic feature selection:** Feature ranking uses LightGBM gain (`random_state=42`, `deterministic=True`, `force_col_wise=True`, `n_jobs=1`) fit strictly on `train` once. All three benchmark seeds (`[42, 100, 2024]`) share the same saved feature list.
* **Strict `<` chronological split with boundary tie routing:** Splits cut on `TransactionDT` values (`train < val_start_dt <= val < test_start_dt <= test`). Rows sharing a boundary timestamp go to the later split, and actual row proportions are reported alongside target `(0.60, 0.20, 0.20)` fractions.
* **Frequency encoding rules for `card1`, `card2`, `addr1`:** Fit on `train` only using normalized frequencies. Missing values are counted as their own level (`"__missing__"`) rather than median-imputed first, unseen values in `val`/`test` map to `0.0`, and `schema.json` marks these columns `integer: false`.
* **Protected integer columns during downcasting:** `TransactionID`, `TransactionDT`, and `isFraud` are excluded from numeric downcasting and are never converted to floats.
* **Dual parquet outputs:**
  * `data/processed/{train,val,test}.parquet` — readable view for generators and fidelity checks (`card1`/`card2`/`addr1` frequency-encoded as floats; other categoricals kept as strings with `"__missing__"` / `"__unknown__"` sentinels; other numerics train-median imputed).
  * `data/processed/{train,val,test}_encoded.parquet` — classifier-ready view derived from the readable frame with remaining categoricals ordinal-encoded (train-only mapping; unseen mapped to `len(train_categories)`), preserving the exact same 30–50 feature columns.
* **Missing-value indicators budget:** Disabled by default (`ADD_MISSING_INDICATORS = False`); when enabled, any indicators count strictly toward the 50-feature maximum.
