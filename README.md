# Synfra — Privacy-Preserving Synthetic Fraud Data Generator

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2013.2-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost GPU](https://img.shields.io/badge/XGBoost-3.5%20GPU-189AB4)
![SDV 2.2](https://img.shields.io/badge/SDV-2.2.1-4B8BBE)
![FastAPI](https://img.shields.io/badge/FastAPI-V3%20API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-38%2F38%20passing-2EA44F)

End-to-end, chronologically evaluated benchmark and local audit platform for **synthetic tabular fraud generation** on the **IEEE-CIS Fraud Detection** dataset (`590,540` transactions, `3.38%–3.90%` fraud). Synfra rigorously tests whether deep generative models (**CTGAN**, **TVAE**, **TabDDPM**) outperform classical imbalance methods (**No Resampling**, **Class Weights**, **SMOTENC**) under strict chronological splits, equal-budget tuning, validation-only thresholding, real temporal drift floors, and empirical memorization audits (**DCR** + black-box distance-based **MIA**).

> **Privacy & Compliance Disclaimer:** Empirical metrics (`DCR`, `MIA`) measure memorization risk against **specific attacks only**. This project does **not** implement formal Differential Privacy (`DP-SGD` / `DP-CTGAN`), and its outputs must **not** be labeled DPDP compliant, GDPR compliant, anonymous, or mathematically guaranteed private.

---

## Documentation & Artifacts

| Document | Description |
| :--- | :--- |
| **[Evaluation_Report.md](Evaluation_Report.md)** | Full V1–V3 research evaluation report with math definitions, all `16` figures, root-cause diagnostics, and per-seed appendices |
| **[System_Architecture.md](System_Architecture.md)** | Complete architecture specification with `7` Mermaid diagrams, module map, REST API contract, security controls, and test map |
| **[reports/audit_report_v1_v2.html](reports/audit_report_v1_v2.html)** | Self-contained HTML audit report with embedded base64 plots and disclaimers |
| **[reports/figures/README.md](reports/figures/README.md)** | Complete 16-figure visual gallery & index |
| **[reports/tables/](reports/tables/)** | Publication-ready `master_leaderboard.{csv,md,tex}`, `paired_win_loss_table.{csv,md}`, and `model_card_reproducibility.{csv,md}` |
| **[reports/v1_research_report.md](reports/v1_research_report.md)** / **[v2_research_report.md](reports/v2_research_report.md)** | Milestone reports for Version 1 (MVP) and Version 2 (Full Benchmark) |

---

## Headline Empirical Results

All metrics are **`mean ± std` (`ddof=1`) across 3 seeds `[42, 100, 2024]`** on the untouched newest chronological `test` split (`118,108` rows, `3.4409%` fraud), using GPU XGBoost (`25` Optuna trials/cell, early stopping & thresholds on real `val` only).

| Method | Role / Finding | Aug PR-AUC | Lift vs `none` | TSTR PR-AUC (`51,751` rows) | Corr MAE ↓ | C2ST AUC ↓ | DCR In-Time | MIA In-Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`smotenc_0.5x`** | **Best real-data augmentation** | **`0.4983 ± 0.0017`** | **`+0.0109`** (`3/3`) | — | — | — | `0.5988*` | — |
| `none` | Raw training reference (TRTR) | `0.4873 ± 0.0066` | `0.0000` | — | — | — | — | — |
| `class_weights` | Fixed `spw = 28.56` | `0.4658 ± 0.0014` | `-0.0216` (`0/3`) | — | — | — | — | — |
| `ctgan_0.5x` | SDV `2.2.1` GAN (`~315s` fraud / `~1,410s` legit) | `0.4740 ± 0.0061` | `-0.0133` (`0/3`) | `0.2462 ± 0.0519` (`50.4%`) | `0.1114` | `1.0000` | `0.5032` | `0.5026` |
| `tvae_0.5x` | SDV `2.2.1` VAE (`~423s` fraud / `~1,983s` legit) | `0.4766 ± 0.0063` | `-0.0107` (`0/3`) | `0.2268 ± 0.0260` (`46.6%`) | `0.0772` | `0.9999` | `0.4897` | `0.5001` |
| **`tabddpm_0.5x`** | **Best standalone synthetic (TSTR & fidelity)** | `0.4763 ± 0.0060` | `-0.0110` (`0/3`) | **`0.3905 ± 0.0205` (`80.1%`)** | **`0.0665`** | **`0.9833`** | `0.5191` | `0.5041` |
| *Real Drift Floor* | *`train` vs. `later` real fraud* | — | — | — | *`0.0679`* | *`0.8597`* | — | — |

*\*`SMOTENC` DCR (`0.5988` in-time, `0.8640` later, `exact_match=0.0030`) is a single-seed (`seed=42`) positive control.*

### Key Takeaways

- **For maximizing fraud detection with full real data:** Use **`SMOTENC (0.5×)`** (`0.4983` PR-AUC, `3/3` wins). Unconditional deep generators did not beat raw training when augmenting `11,988` real fraud rows.
- **For standalone synthetic data replacement (TSTR):** **`TabDDPM`** decisively wins at **`0.3905` PR-AUC (`80.1%` of full-354k TRTR)**, matches the real temporal drift floor on joint correlations (`Corr MAE = 0.0665` vs. `0.0679`), runs **`4.6×–6.5×` faster** (`66s` fraud / `306s` legit on RTX 3050 `4 GB`), and uses **`26.2 MB` VRAM**.
- **Empirical privacy:** Zero DCR memorization flags (`0/3` seeds) and near-random black-box MIA AUCs (`0.5001–0.5041`) with `0.0000` exact matches across all generators. *(AUC near `0.50` is not a privacy guarantee.)*

| Augmentation Utility (V1 + V2) | Fidelity vs. Real Drift Floor | Standalone TSTR vs. TRTR |
| :---: | :---: | :---: |
| ![Augmentation PR-AUC](reports/figures/01_augmentation_pr_auc.png) | ![Fidelity vs Drift Floor](reports/figures/04_fidelity_vs_drift_floor.png) | ![TSTR vs TRTR](reports/figures/06_tstr_vs_trtr.png) |

---

## Architecture Overview

```mermaid
flowchart LR
    RAW["IEEE-CIS Raw CSVs<br/>(train_transaction + identity)"] --> DP["Chronological Pipeline<br/>PyArrow load, strict &lt; split,<br/>50 train-selected features"]
    DP --> ML["Modeling &amp; Evaluation (src/)<br/>SMOTENC, CTGAN, TVAE, TabDDPM<br/>GPU XGBoost + Optuna (25 trials)<br/>Fidelity, TSTR, DCR, MIA"]
    ML --> STORE["Parquet Caches, MLflow SQLite,<br/>16 PNGs, Tables &amp; HTML Report"]
    ML --> API["FastAPI Backend (api/)<br/>Single-worker FIFO Queue<br/>127.0.0.1:8000 (no auth)"]
    STORE --> API
    API -- "HTTP only (API_URL)" --> UI["Streamlit Dashboard (ui/)<br/>Results | Fidelity | Utility<br/>Privacy | Downloads"]
```

---

## Repository Layout

```text
Synfra/
├── api/                          # FastAPI backend (main.py, schemas.py, tasks.py)
├── ui/                           # Streamlit 5-tab dashboard (app.py, API_URL client only)
├── src/
│   ├── config.py                 # Paths, seeds, split fractions, GPU-sized defaults
│   ├── generation_service.py     # Shared cache-or-live-train service for FastAPI
│   ├── run_benchmark.py          # V1 multi-seed benchmark runner (24 cells, MLflow)
│   ├── run_benchmark_v2.py       # V2 runner (aug, fidelity, mia, tstr, MLflow)
│   ├── data_pipeline/            # loader.py (PyArrow, strict < split), preprocessor.py
│   ├── models/                   # classifiers.py (GPU XGBoost), classical.py, generators/
│   └── evaluation/               # sanity, metrics, fidelity, utility, privacy, report_generator
├── scripts/                      # Kaggle download, verify_splits, visual/curve generators
├── tests/                        # 8 pytest modules (38/38 passing, no Kaggle/GPU required)
├── reports/                      # V1/V2 reports, audit_report_v1_v2.html, figures/, tables/
├── utils/logger.py               # Shared stdout + daily file logger (logs/)
├── data/                         # Excluded from git (raw, processed, synthetic, api_jobs)
├── mlruns/                       # Excluded from git (local SQLite MLflow DB)
├── Evaluation_Report.md          # Unified research evaluation report
├── System_Architecture.md        # Detailed system architecture documentation
└── requirements.txt              # Python dependencies
```

---

## Quickstart

### 1. Environment Setup (Python 3.12)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: `weasyprint` is optional and commented out in `requirements.txt` for Windows compatibility. When GTK/Pango system libraries are absent, `report_generator.py` falls back cleanly to self-contained HTML and reports PDF export as unavailable.)*

### 2. Run Test Suite (No Kaggle Data or GPU Needed)

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

### 3. Prepare Data (Phase 1.1)

```powershell
# Smoke-test end-to-end on the synthetic fixture
python scripts/download_and_prepare.py --fixture

# Download from Kaggle (requires KAGGLE_API_TOKEN in .env and accepted rules)
python scripts/download_and_prepare.py

# Or process manually placed CSVs in data/raw/
python scripts/download_and_prepare.py --skip-download

# Standalone chronological split verification
python scripts/verify_splits.py data/processed/train.parquet data/processed/val.parquet data/processed/test.parquet
```

### 4. Run Benchmarks & Visuals (V1 & V2)

```powershell
# V1 benchmark (none, class_weights, smotenc, ctgan × 3 seeds)
python -m src.run_benchmark --smoke     # quick check
python -m src.run_benchmark             # full 24-cell run

# V2 benchmark (ctgan, tvae, tabddpm × aug, fidelity, mia, tstr)
python -m src.run_benchmark_v2 --smoke
python -m src.run_benchmark_v2 --generators ctgan,tvae,tabddpm --seeds 42,100,2024 --components aug,fidelity,mia,tstr

# Regenerate visuals, tables, and self-contained HTML audit report
python scripts/generate_visuals.py
python scripts/generate_extended_visuals.py
python scripts/generate_curves.py
python -m src.evaluation.report_generator

# Inspect local SQLite MLflow tracking UI
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

### 5. Launch Local App (V3 — FastAPI + Streamlit)

Open two terminals:

```powershell
# Terminal 1 — FastAPI backend (binds to 127.0.0.1:8000, no auth)
.\.venv\Scripts\python.exe -m api.main

# Terminal 2 — Streamlit dashboard (talks only to API_URL)
$env:API_URL="http://127.0.0.1:8000"
.\.venv\Scripts\streamlit.exe run ui/app.py
```

**Core API endpoints:**
- `POST /api/v1/generate` — `{generator: CTGAN|TVAE|TabDDPM, ratio: 0.5|1|2, seed, force_retrain}` → `202` + UUID `job_id` *(reuses cached V1/V2 pools when available)*
- `GET /api/v1/status/{job_id}` — `queued | running | done | failed` + metrics JSON *(disk-persisted)*
- `GET /api/v1/download/{job_id}/csv` & `/report` — `404` unknown/invalid UUID, `409` not ready *(HTML fallback if PDF unavailable)*
- `GET /api/v1/health`, `GET /api/v1/jobs`, `GET /api/v1/benchmark/summary`, `GET /api/v1/benchmark/figures/{filename}`

---

## Key Methodological Decisions & Deviations

- **Strict `<` chronological split with boundary tie routing:** `train` (`354,324`, `60.00%`) `< val_start_dt <= val` (`118,108`, `20.00%`) `< test_start_dt <= test` (`118,108`, `20.00%`); identical timestamps never straddle splits.
- **Train-only 50-feature schema & correlation dedup:** Drops `>80%` missingness (`74` cols) and constants (`V107`), ranks `V*` by train-only gain (`seed=42`, skipping `|corr| > 0.95` duplicates), and freezes the list across all seeds. *(`data/processed/schema.json` was generated with LightGBM gain prior to migrating the codebase to GPU XGBoost and left frozen for fair cross-version comparison.)*
- **Frequency encoding & dual Parquet views:** `card1`, `card2`, `addr1` are train-only normalized-frequency encoded (missing as `"__missing__"`, unseen=`0.0`, `integer: false`). Readable `*.parquet` files feed generators/fidelity/privacy; ordinal `*_encoded.parquet` files feed classifiers. Protected integer ID/DT/label columns are never float-downcast.
- **Exact-count `SMOTENC` & GPU XGBoost:** Uses `SMOTENC` for mixed numeric/categorical data with exact new-row counts `round(r × n_fraud)`, fixed `scale_pos_weight = n_neg / n_pos` for `class_weights`, and reusable `xgb.DMatrix` buffers across `25` Optuna trials/cell.
- **SDV `2.2.1` & 4 GB GPU sizing:** Explicit metadata, `int64` casting for whole-number columns, `log1p`/`expm1` on `TransactionAmt`, nested ratio slices (`0.5× ⊂ 1× ⊂ 2×`), and pre-filter sanity logging. Self-contained PyTorch `TabDDPM` uses Gaussian + multinomial diffusion with cosine schedule and train-only `QuantileTransformer`.
- **Option A DCR & black-box MIA:** Utility generators train on `100%` of `train` fraud; privacy audits run a separate `85/15` split (`in_time_control`) alongside `later_control` (`val + test`). MIA scales features strictly on the released synthetic dataset and documents an explicit threat model.
- **Local-only V3 serving:** Single-worker FIFO queue prevents concurrent GPU OOMs; `RLock` + retry handles Windows `os.replace` sharing contention; Jinja2 `autoescape=True` and UUID/filename allowlisting protect HTTP/report boundaries.

---

## Scope, Legal & Licensing Notes

- **Out of scope (V1–V3):** Formal Differential Privacy (`DP-SGD` / `DP-CTGAN`), arbitrary user-uploaded CSV schemas, authentication/TLS, and container deployment.
- **Security:** API binds to `127.0.0.1:8000` by default with no auth — do not expose publicly without adding authentication and TLS.
- **Kaggle rules:** Do not publish or redistribute synthetic rows derived from IEEE-CIS without checking the Kaggle competition rules.
- **SDV license:** Review SDV's license terms before deploying or commercializing `CTGAN`/`TVAE` components.
