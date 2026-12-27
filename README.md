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
* **Fixed deterministic feature selection:** Feature ranking uses deterministic XGBoost `total_gain` (`seed=42`, `tree_method="hist"`, `device="cpu"`, `nthread=1`) fit strictly on `train` once. All three benchmark seeds (`[42, 100, 2024]`) share the same saved feature list. *(Note: if `data/processed/schema.json` was generated prior to replacing LightGBM with XGBoost, re-run `python scripts/download_and_prepare.py --skip-download` only if you want to regenerate it with XGBoost.)*
* **Strict `<` chronological split with boundary tie routing:** Splits cut on `TransactionDT` values (`train < val_start_dt <= val < test_start_dt <= test`). Rows sharing a boundary timestamp go to the later split, and actual row proportions are reported alongside target `(0.60, 0.20, 0.20)` fractions.
* **Frequency encoding rules for `card1`, `card2`, `addr1`:** Fit on `train` only using normalized frequencies. Missing values are counted as their own level (`"__missing__"`) rather than median-imputed first, unseen values in `val`/`test` map to `0.0`, and `schema.json` marks these columns `integer: false`.
* **Protected integer columns during downcasting:** `TransactionID`, `TransactionDT`, and `isFraud` are excluded from numeric downcasting and are never converted to floats.
* **Dual parquet outputs:**
  * `data/processed/{train,val,test}.parquet` — readable view for generators and fidelity checks (`card1`/`card2`/`addr1` frequency-encoded as floats; other categoricals kept as strings with `"__missing__"` / `"__unknown__"` sentinels; other numerics train-median imputed).
  * `data/processed/{train,val,test}_encoded.parquet` — classifier-ready view derived from the readable frame with remaining categoricals ordinal-encoded (train-only mapping; unseen mapped to `len(train_categories)`), preserving the exact same 30–50 feature columns.
* **Missing-value indicators budget:** Disabled by default (`ADD_MISSING_INDICATORS = False`); when enabled, any indicators count strictly toward the 50-feature maximum.
* **SMOTENC instead of plain SMOTE (Phase 1.2):** Because 5 categorical columns remain (`ProductCD`, `card4`, `card6`, `P_emaildomain`, `R_emaildomain`), `src/models/classical.py` uses `SMOTENC` on `train` only so interpolation does not invent invalid category codes. Ratio `r ∈ {0.5, 1.0, 2.0}` means `round(r * n_fraud)` **new** synthetic fraud rows (matching generators), equivalent to `sampling_strategy = (n_fraud * (1 + r)) / n_legit`.
* **Fixed `scale_pos_weight`, GPU XGBoost & val-only metrics (Phase 1.2):** Replaced LightGBM with GPU XGBoost (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`, reusing `xgb.DMatrix` across Optuna trials to eliminate repeated CPU→GPU copies). `scale_pos_weight` is fixed at `n_neg / n_pos` for Class Weights (`1.0` otherwise) and is not tuned by Optuna. Every method uses the same XGBoost search space, `TPESampler(seed=seed)`, `N_TRIALS=25`, and early stopping on real `val` `aucpr`. Thresholds are calibrated on `val` only; `test_precision_p50` / `test_precision_p80` are reported alongside `recall_at_p50` / `recall_at_p80`, and unreachable target precision on `val` is reported as `None`/`NA` (not `0`).
* **CTGAN & domain sanity checks (Phase 1.3):**
  * `CTGANGenerator` (`sdv 2.2.1`) trains strictly on readable `train` fraud rows (excluding `TransactionID`, `TransactionDT`, `isFraud`) with explicit `Metadata` built from `schema.json` and `enable_gpu=True` when CUDA is available.
  * Defaults sized for a 4 GB VRAM GPU (`CTGAN_BATCH_SIZE=1000`, `CTGAN_PAC=10`, `CTGAN_EPOCHS=300`, `generator_dim=(256, 256)`, `discriminator_dim=(256, 256)`). Measured on RTX 3050 4 GB (`11,988` fraud rows): `bs=250` → `4.69s/ep` (`51.7 MB`), `bs=500` → `2.24s/ep` (`59.0 MB`, ~11.7 min/300 ep), `bs=1000` → `1.09s/ep` (`78.4 MB`, ~6.0 min/300 ep). TF32 matmul and `cudnn.benchmark` are enabled when CUDA is available.
  * Applies `log1p`/`expm1` to `TransactionAmt` by default to reduce heavy right-skew before CTGAN's mode-specific normalization.
  * Train once per `(generator, seed)` and draw nested slices (`0.5x ⊂ 1.0x ⊂ 2.0x`). Always record **pre-filter** sanity pass rate; note SDV enforces min/max and rounding by default, so a high pass rate is expected and is weak evidence on its own.
  * **Licence note:** Review SDV's licence terms before deploying V3.
* **DCR privacy audit (Phase 1.4, Option A):**
  * Gower-style Distance to Closest Record (`src/evaluation/privacy.py`) compares equal-sized `members` and `control` reference sets (`repeats=3`) and reports `median`, `p5`, `share_closer_to_members`, and `exact_match_rate`.
  * **Option A:** Benchmark utility generators train on **100%** of `train` fraud (fair comparison against `SMOTENC`/Class Weights). Privacy audits additionally run a dedicated **85/15** split of `train`-period fraud so memorization is separated from temporal drift via an **in-time control** (heuristic flag at `share_closer_to_members > 0.60`), alongside the **later-period** (`val`/`test`) control.
  * *Wording rule:* DCR only measures empirical memorization risk against this specific distance test — never label outputs "safe", "anonymous", "DPDP compliant", or "GDPR compliant".
* **V1 Benchmark runner & MLflow tracking (Phase 1.5):**
  * `python -m src.run_benchmark` runs all 24 V1 cells (`none`, `class_weights`, `smotenc` `0.5x/1x/2x`, `ctgan` `0.5x/1x/2x` × 3 seeds), logs everything via `utils/logger.py`, caches each cell JSON (with config hash) for crash resume, trains CTGAN once per seed with nested ratio slices, runs the Option A 85/15 DCR audit per seed, logs params & metrics to local SQLite MLflow (`mlruns/mlflow.db`, disable with `--no-mlflow`), and outputs CSV + Markdown tables (`mean ± std`, `ddof=1`).
  * Quick smoke test: `python -m src.run_benchmark --smoke`
  * Full V1 run: `python -m src.run_benchmark`
  * View MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`
* **Version 2 Full Benchmark (Phases 2.1–2.4):**
  * **Phase 2.1:** `TVAEGenerator` (`sdv 2.2.1`, explicit metadata + `int64` rounding + `log1p`/`expm1` on `TransactionAmt`) and a self-contained PyTorch `TabDDPMGenerator` (`src/models/generators/tabddpm.py`, Gaussian + multinomial diffusion, cosine schedule, train-only `QuantileTransformer`).
  * **Phase 2.2:** `src/evaluation/fidelity.py` (KS, std-normalized Wasserstein, category TVD, correlation-matrix delta, 5-fold Real-vs-Synthetic XGBoost AUC, and the real temporal **drift floor**).
  * **Phase 2.3:** `src/evaluation/utility.py` (paired augmentation lift + TSTR with synthetic legitimate `50k` subsample and synthetic fraud, tuning/thresholding explicitly on real `val`, evaluated on real `test`).
  * **Phase 2.4:** Distance-based black-box MIA added to `src/evaluation/privacy.py` with explicit threat model and balanced in-time (primary) + later-period (secondary) controls.
  * Runner: `python -m src.run_benchmark_v2 --smoke` (or `--generators ctgan,tvae,tabddpm --seeds 42,100,2024 --components aug,fidelity,mia,tstr`). Reuses cached V1 CTGAN pools automatically.
