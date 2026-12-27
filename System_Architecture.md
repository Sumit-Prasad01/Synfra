# System Architecture: Synfra — Synthetic Fraud Data Generator (V1–V3)

| Field | Value |
| :--- | :--- |
| **System Name** | Synfra (IEEE-CIS Fixed-Schema Synthetic Fraud Pipeline & Local Audit App) |
| **Architecture Date** | 2026-12-27 |
| **Runtime Target** | Local Python `3.12.9` (Windows / Linux), NVIDIA RTX 3050 (`4 GB` VRAM) or CPU |
| **Schema Scope** | Fixed 50-feature IEEE-CIS schema (`45` numeric, `5` categorical) |
| **Deployment Mode** | Localhost FastAPI (`127.0.0.1:8000`) + Streamlit (`API_URL`) — no container/cloud deployment |
| **Explicit Non-Goals** | No arbitrary CSV uploads, no formal Differential Privacy (`DP-SGD`), no built-in auth |

> **Governance & Compliance Note:** Empirical privacy checks (`DCR` and black-box `MIA`) assess memorization risk against specific attacks only. The system does **not** enforce formal Differential Privacy and must **not** be advertised as DPDP, GDPR, or mathematically anonymous/private.

---

## Table of Contents

1. [High-Level System Architecture](#1-high-level-system-architecture)
2. [Repository & Module Map](#2-repository--module-map)
3. [Data Pipeline & Anti-Leakage Architecture](#3-data-pipeline--anti-leakage-architecture)
4. [Modeling Architecture (Generators & Classifiers)](#4-modeling-architecture-generators--classifiers)
5. [Evaluation, Privacy Audit & Reporting Architecture](#5-evaluation-privacy-audit--reporting-architecture)
6. [FastAPI Backend & Asynchronous Job Queue (V3)](#6-fastapi-backend--asynchronous-job-queue-v3)
7. [Streamlit Dashboard Architecture (V3)](#7-streamlit-dashboard-architecture-v3)
8. [Security, Reliability & Operational Constraints](#8-security-reliability--operational-constraints)
9. [Storage Layout, Caching & Reproducibility](#9-storage-layout-caching--reproducibility)
10. [Verification & Test Architecture](#10-verification--test-architecture)
11. [Known Technical Debt & Extension Path](#11-known-technical-debt--extension-path)

---

## 1. High-Level System Architecture

Synfra separates **offline ML experimentation and evaluation (`src/`)** from **thin HTTP orchestration (`api/`)** and **API-only presentation (`ui/`)**. Zero ML, preprocessing, or direct disk-reading logic lives inside the Streamlit UI, and zero ML logic lives inside `api/`.

```mermaid
flowchart TD
    subgraph DATA["Data & Artifact Layer (gitignored data/)"]
        RAW["data/raw/<br/>train_transaction.csv<br/>train_identity.csv"]
        PROC["data/processed/<br/>train, val, test.parquet<br/>*_encoded.parquet<br/>schema.json"]
        BENCH["data/synthetic/<br/>benchmark_v1/ &amp; benchmark_v2/<br/>pools, JSON caches, CSVs"]
        JOBS["data/synthetic/api_jobs/{uuid}/<br/>status.json, synthetic_fraud.csv,<br/>audit_report.html (.pdf)"]
        MLF["mlruns/mlflow.db<br/>SQLite MLflow Store"]
        REP["reports/<br/>figures/ (16 PNGs)<br/>tables/, *.md, audit_report_v1_v2.html"]
    end

    subgraph CORE["Core ML, Evaluation & Service Layer (src/)"]
        DP["data_pipeline/<br/>loader.py, preprocessor.py"]
        MOD["models/<br/>classifiers.py, classical.py<br/>generators/ (base, sdv_models, tabddpm)"]
        EVAL["evaluation/<br/>sanity.py, metrics.py, fidelity.py<br/>utility.py, privacy.py, report_generator.py"]
        RUN["Batch Runners<br/>run_benchmark.py (V1)<br/>run_benchmark_v2.py (V2)"]
        SVC["generation_service.py<br/>Cache Lookup or Live Train"]
    end

    subgraph API["Serving Layer (api/ — 127.0.0.1:8000)"]
        FAST["FastAPI (main.py)<br/>Strict Pydantic Enums (schemas.py)"]
        QUEUE["JobManager (tasks.py)<br/>Single-Worker FIFO Queue<br/>RLock + Atomic JSON"]
    end

    subgraph UI["Presentation Layer (ui/)"]
        ST["Streamlit Dashboard (app.py)<br/>Results, Fidelity, Utility, Privacy, Downloads"]
    end

    RAW --> DP --> PROC
    PROC --> RUN
    RUN --> MOD
    RUN --> EVAL
    RUN --> BENCH
    RUN --> MLF
    BENCH --> REP

    ST -- "HTTP only (API_URL)" --> FAST
    FAST --> QUEUE --> SVC
    SVC --> BENCH
    SVC --> PROC
    SVC --> MOD
    SVC --> EVAL
    SVC --> JOBS
    FAST -- "Read-only summary &amp; PNGs" --> REP
    FAST -- "Read-only CSV/JSON" --> BENCH
```

### Layer Responsibility Matrix

| Layer | Directory | Core Responsibility | Forbidden Coupling |
| :--- | :--- | :--- | :--- |
| **Config & Logging** | `src/config.py`, `utils/logger.py` | Single source of truth for paths, seeds, hyperparams, thresholds, and unified console+file logging (`logs/log_YYYY-MM-DD.log`). | No side-effect training or HTTP imports. |
| **Data Pipeline** | `src/data_pipeline/` | Memory-safe PyArrow CSV load, left-join check, strict `<` chronological split, train-only feature selection & dual Parquet output. | Never loads `test_*.csv`; never fits transforms on `val`/`test`. |
| **Modeling** | `src/models/` | `BaseGenerator` contract (`CTGAN`, `TVAE`, `TabDDPM`), classical resampling (`none`, `class_weights`, `SMOTENC`), GPU XGBoost + Optuna tuner. | Never reads `test` labels during tuning. |
| **Evaluation** | `src/evaluation/` | Domain sanity, val-thresholded metrics, fidelity vs. drift floor, TSTR/augmentation lift, Option A DCR & MIA, HTML/PDF audit report. | Never emits compliance claims. |
| **Orchestration** | `src/run_benchmark*.py`, `src/generation_service.py` | Multi-seed resumable CLI runners, MLflow logging, and reusable single-job service consumed by FastAPI. | Never exposes HTTP primitives. |
| **Serving API** | `api/` | Input validation (Pydantic enums, UUID checks), single-worker GPU queue, disk-persisted job state, artifact streaming. | Zero ML logic; no direct training inside request threads. |
| **Dashboard UI** | `ui/app.py` | Five-tab visualization, job submission/polling, and one-click CSV/report downloads. | Talks **only** to `API_URL`; never imports `src/` or reads `data/`. |

---

## 2. Repository & Module Map

```text
Synfra/
├── api/
│   ├── __init__.py
│   ├── main.py                      # FastAPI app factory, REST endpoints, localhost default
│   ├── schemas.py                   # Pydantic enums (GeneratorEnum, RatioEnum, JobStatusEnum)
│   └── tasks.py                     # Single-worker FIFO JobManager, UUID validation, RLock atomic JSON
├── scripts/
│   ├── download_and_prepare.py      # Kaggle API (.env) download + Phase 1.1 runner + verify_splits
│   ├── verify_splits.py             # Standalone split ordering & anti-leakage checker
│   ├── generate_visuals.py          # Generates figures 01–08
│   ├── generate_extended_visuals.py # Generates figures 09, 10, 12, 13, 14 + reports/tables/
│   └── generate_curves.py           # Generates cached curve NPZs + figures 11, 15, 16
├── src/
│   ├── config.py                    # Global constants, seeds [42, 100, 2024], VRAM-tuned defaults
│   ├── generation_service.py        # Shared cache-or-live-train service for FastAPI jobs
│   ├── run_benchmark.py             # V1 CLI runner (24 cells, resume cache, SQLite MLflow)
│   ├── run_benchmark_v2.py          # V2 CLI runner (aug, fidelity, mia, tstr, SQLite MLflow)
│   ├── data_pipeline/
│   │   ├── loader.py                # PyArrow streaming CSV loader, strict < split, make_fixture()
│   │   └── preprocessor.py          # Train-only feature selection, corr dedup, freq enc, schema.json
│   ├── models/
│   │   ├── classifiers.py           # GPU XGBoost + reusable DMatrix + 25-trial Optuna TPESampler
│   │   ├── classical.py             # none, fixed class_weights, exact-count SMOTENC
│   │   └── generators/
│   │       ├── base.py              # BaseGenerator ABC, seed_everything, sample_valid, nested slices
│   │       ├── sdv_models.py        # CTGANGenerator & TVAEGenerator (SDV 2.2.1 wrappers)
│   │       └── tabddpm.py           # Self-contained PyTorch Gaussian + Multinomial diffusion
│   └── evaluation/
│       ├── metrics.py               # val-only F1/P50/P80 thresholds & test evaluation
│       ├── sanity.py                # Range, non-negativity, integer & category violation checks
│       ├── fidelity.py              # KS, std-norm Wasserstein, TVD, corr delta, C2ST + drift floor
│       ├── utility.py               # Augmentation lift & TSTR assembly/evaluation
│       ├── privacy.py               # Option A 85/15 split, dual-control DCR & black-box MIA
│       └── report_generator.py      # Jinja2 (autoescape) HTML + WeasyPrint PDF fallback
├── ui/
│   └── app.py                       # 5-tab Streamlit dashboard (API_URL client only)
├── utils/
│   └── logger.py                    # Shared stdout + daily file logger
├── reports/
│   ├── audit_report_v1_v2.html      # Self-contained V1+V2 HTML audit report (~2.07 MB)
│   ├── v1_research_report.md        # V1 milestone research report
│   ├── v2_research_report.md        # V2 milestone research report
│   ├── figures/                     # 16 publication-quality PNGs + README.md index
│   └── tables/                      # master_leaderboard, paired_win_loss, model_card (csv/md/tex)
├── tests/                           # 8 pytest modules, 38 passing tests (no Kaggle/GPU required)
├── Evaluation_Report.md             # Unified V1–V3 research evaluation report
├── System_Architecture.md           # This document
├── README.md                        # Quickstart & deviations log
└── requirements.txt                 # Core V1/V2/V3 dependencies (WeasyPrint optional on Windows)
```

---

## 3. Data Pipeline & Anti-Leakage Architecture

The data pipeline (`src/data_pipeline/`) is designed around two hard constraints: **fit in <20 GB RAM on Windows** (avoiding pandas `float64` block-consolidation OOMs on the `434`-column IEEE-CIS join) and **guarantee zero temporal or statistical leakage**.

```mermaid
flowchart LR
    CSV["train_transaction.csv<br/>train_identity.csv<br/>(reject test_*.csv)"] --> PA["PyArrow Streaming Load<br/>explicit float32 / int64 / int8 / string<br/>to_pandas(self_destruct=True)"]
    PA --> JOIN["Left Join on TransactionID<br/>Verify 1:1 key &amp; row count (590,540)"]
    JOIN --> SORT["Sort by TransactionDT asc<br/>Index-based strict &lt; cuts<br/>(ties route to later split)"]

    SORT --> TR["train (354,324)"]
    SORT --> VA["val (118,108)"]
    SORT --> TE["test (118,108)"]

    TR --> FIT["Train-Only Fit:<br/>1. Drop &gt;80% missing &amp; constants<br/>2. Rank V* by gain (seed=42)<br/>3. Skip |corr| &gt; 0.95 V* dupes<br/>4. Freq-encode card1, card2, addr1<br/>5. Fit medians &amp; cat vocabularies"]

    FIT --> SCHEMA["schema.json<br/>bounds, integer flags,<br/>valid categories, meta"]
    FIT --> READ["Readable Parquets<br/>{train,val,test}.parquet<br/>(strings + sentinels for generators)"]
    READ --> ENC["Encoded Parquets<br/>*_encoded.parquet<br/>(ordinal ints for classifiers)"]
    VA --> READ
    TE --> READ
```

### Dual-View Parquet Contract

| Artifact | Purpose | `card1`, `card2`, `addr1` | Remaining 5 Categoricals | Protected Cols (`ID`, `DT`, `isFraud`) |
| :--- | :--- | :--- | :--- | :--- |
| `{train,val,test}.parquet` | Generators (`CTGAN`, `TVAE`, `TabDDPM`), `sanity.py`, `fidelity.py`, `privacy.py` | Normalized train frequency (`missing` as own level, unseen=`0.0`, `integer: false`) | Strings with `"__missing__"` / `"__unknown__"` sentinels | Exact integers (`int64` / `int8`), never float-downcast |
| `*_encoded.parquet` | `SMOTENC`, XGBoost GPU classifier, Optuna tuning | Same float frequency values | Train-only ordinal codes (unseen=`len(cats)`) | Same exact integers |
| `schema.json` | Single schema contract across generators, sanity checks, and API | `type: numeric`, `integer: false`, `min`, `max` | `type: categorical`, `values: [...]` | Listed under `meta` (excluded from features) |

---

## 4. Modeling Architecture (Generators & Classifiers)

### 4.1 Generator Class Hierarchy

All generative models implement `BaseGenerator` (`src/models/generators/base.py`), exposing identical `fit`, `sample`, `save`, and `load` semantics. `sample_valid()` wraps generation to collect exact requested valid counts while **always recording the pre-filter sanity pass rate** before dropping any invalid rows.

```mermaid
classDiagram
    class BaseGenerator {
        <<abstract>>
        +fit(df, schema, seed) BaseGenerator
        +sample(n) DataFrame
        +save(path) Path
        +load(path) BaseGenerator
    }

    class _BaseSDVGenerator {
        +sdv_metadata Metadata
        +log_transform_cols tuple
        +enable_gpu bool
        #_prepare_fit_frame(df, schema)
        #_postprocess(raw_df)
    }

    class CTGANGenerator {
        +epochs=300
        +batch_size=1000
        +pac=10
        +generator_dim=(256,256)
        +discriminator_dim=(256,256)
    }

    class TVAEGenerator {
        +epochs=300
        +batch_size=500
        +embedding_dim=128
        +compress_dims=(128,128)
        +decompress_dims=(128,128)
        +loss_factor=2
    }

    class TabDDPMGenerator {
        +n_steps=500 (cosine)
        +epochs=250
        +batch_size=512
        +hidden_dims=(256,512,512,256)
        +qt QuantileTransformer
        +model _TabDDPMMLP
    }

    BaseGenerator <|-- _BaseSDVGenerator
    _BaseSDVGenerator <|-- CTGANGenerator
    _BaseSDVGenerator <|-- TVAEGenerator
    BaseGenerator <|-- TabDDPMGenerator
```

**Key SDV `2.2.1` Integration Safeguards (`sdv_models.py`):**
* Passes explicit dict `{table: df}` to `fit()` and `main_table_name=table` to `sample()`.
* Reloads persisted models via `sdv.utils.load_synthesizer()` (instead of removed classmethod `.load()`).
* Casts whole-number `integer: true` columns to `int64` prior to `fit()` so SDV preserves native integer rounding without `computer_representation` metadata.
* Uses `enable_gpu=True` when CUDA is available and applies `log1p`/`expm1` to `TransactionAmt`.

### 4.2 Self-Contained PyTorch `TabDDPM` Architecture

```mermaid
flowchart LR
    X["Readable Train Rows<br/>(45 numeric + 5 cat)"] --> NUM["Numeric Branch<br/>log1p(TransactionAmt)<br/>QuantileTransformer (normal)"]
    X --> CAT["Categorical Branch<br/>Train-only integer codes<br/>One-hot / q(x_t | x_0)"]

    NUM --> FWD_G["Gaussian Forward Diffusion<br/>Cosine beta schedule (T=500)<br/>Add epsilon noise"]
    CAT --> FWD_M["Multinomial Forward Diffusion<br/>Uniform categorical noise"]

    T["Timestep t"] --> SIN["Sinusoidal Embedding<br/>(dim=128)"]

    FWD_G --> MLP["Denoising MLP<br/>(256 -&gt; 512 -&gt; 512 -&gt; 256)<br/>Time-conditioned"]
    FWD_M --> MLP
    SIN --> MLP

    MLP --> LG["Numeric Loss: MSE(eps, eps_hat)"]
    MLP --> LM["Categorical Loss: KL / CE(x_0)"]
    MLP --> REV["Reverse Sampling (T -&gt; 0)<br/>Inverse QT + expm1 + clip<br/>to schema min/max &amp; int rounding"]
```

### 4.3 Downstream Classifier & Classical Baselines

* **`src/models/classifiers.py` (`tune_and_evaluate_xgb`):** Pure GPU XGBoost (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`). Builds **reusable `xgb.DMatrix` buffers once per cell** across all `25` Optuna `TPESampler(seed=seed)` trials to avoid repeated CPU→GPU copies. Early stopping (`50` rounds) optimizes **real `val` `aucpr`**.
* **`src/models/classical.py`:** Implements `none` (`spw=1.0`), `class_weights` (fixed `spw = n_neg / n_pos = 28.5566`, untuned), and `SMOTENC` (exact integer target `{1: n_fraud + round(r * n_fraud)}` preserving discrete categorical columns).
* **Hardware optimization:** `seed_everything()` enables Ampere TF32 matmul and `cudnn.benchmark = True`. Measured peak VRAM on RTX 3050 (`4 GB`): `TabDDPM 26.2 MB`, `TVAE 33.6 MB`, `CTGAN 78.4 MB`.

---

## 5. Evaluation, Privacy Audit & Reporting Architecture

```mermaid
flowchart TD
    SYNTH["Synthetic Pool<br/>(from BaseGenerator)"] --> SAN["sanity.py<br/>null, min/max, negative amt,<br/>non-integer, invalid category"]
    SYNTH --> FID["fidelity.py<br/>KS, Norm. W, TVD, Corr MAE,<br/>5-fold XGBoost C2ST AUC"]
    FLOOR["Real Drift Floor<br/>(train fraud vs. later fraud)"] --> FID

    SYNTH --> UTIL["utility.py<br/>Augmentation Lift (real + synth fraud)<br/>TSTR (50k legit + 1,751 fraud, val=real)"]
    UTIL --> MET["metrics.py<br/>Val-only F1, P50, P80 thresholds<br/>Test PR-AUC + achieved precision"]

    PRIV_FIT["Option A 85/15 Split<br/>members (10,190) | in-time ctrl (1,798)<br/>later ctrl (8,675)"] --> PRIV["privacy.py<br/>Equal-sized Gower DCR (flag &gt;0.60)<br/>Black-box distance MIA (scaled on synth)"]

    MET --> REP["report_generator.py<br/>Jinja2 (autoescape=True)<br/>Base64 embedded PNGs<br/>WeasyPrint PDF -&gt; HTML fallback"]
    FID --> REP
    PRIV --> REP
    SAN --> REP
```

* **Guardrail enforcement:** `DCR_DISCLAIMER`, `MIA_THREAT_MODEL`, `MIA_INTERPRETATION_NOTE`, `NO_COMPLIANCE_DISCLAIMER`, `KAGGLE_DATA_NOTICE`, and `SDV_LICENSE_NOTICE` are centralized constants imported directly from `src/evaluation/privacy.py` and `src/evaluation/report_generator.py`, guaranteeing consistent wording across HTML reports, API responses, and the Streamlit UI.
* **PDF graceful fallback:** `_try_export_pdf()` isolates `import weasyprint` and `HTML(...).write_pdf(...)` inside `try/except`. When GTK/Pango system libraries are absent (standard on Windows), the self-contained HTML report is still written and served with an explicit unavailability note.

---

## 6. FastAPI Backend & Asynchronous Job Queue (V3)

### 6.1 Job Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> queued : POST /api/v1/generate (202 + UUID)
    queued --> running : Single FIFO worker dequeues
    running --> done : CSV + HTML(/PDF) persisted
    running --> failed : Exception captured in status.json
    done --> [*]
    failed --> [*]
```

### 6.2 Request / Execution Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (API_URL)
    participant API as FastAPI (api/main.py)
    participant JM as JobManager (api/tasks.py)
    participant SVC as generation_service.py
    participant DISK as data/synthetic/api_jobs/{uuid}

    User->>UI: Pick Generator, Ratio, Seed, force_retrain
    UI->>API: POST /api/v1/generate
    API->>API: Validate Pydantic enums
    API->>JM: submit_job(...)
    JM->>DISK: Atomic write status.json (queued, RLock)
    JM-->>API: server-made UUID job_id
    API-->>UI: 202 Accepted {job_id, status: "queued"}

    loop Single background worker thread (1 GPU job at a time)
        JM->>DISK: status = "running"
        JM->>SVC: run_generation_job(...)
        alt force_retrain=false & cache exists
            SVC->>SVC: Load cached V1/V2 pool + nested slice + V2 metrics
        else Live training required
            SVC->>SVC: Fit CTGAN / TVAE / TabDDPM + sample_valid()
        end
        SVC->>DISK: Write synthetic_fraud.csv & audit_report.html (.pdf)
        SVC-->>JM: metrics + artifact paths
        JM->>DISK: Atomic write status.json (done)
    end

    UI->>API: GET /api/v1/status/{job_id}
    API-->>UI: 200 OK {status, metrics, pdf_available, ...}
    UI->>API: GET /api/v1/download/{job_id}/csv
    API-->>UI: 200 OK (text/csv) | 404 unknown | 409 not ready
    UI->>API: GET /api/v1/download/{job_id}/report
    API-->>UI: 200 OK (PDF or HTML + X-PDF-Available header)
```

### 6.3 Complete REST API Contract

| Method | Endpoint | Request / Query | Response Codes | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/api/v1/health` | — | `200` | Returns version, fixed schema label, seeds, `auth_enabled: false`. |
| `POST` | `/api/v1/generate` | `{generator: CTGAN\|TVAE\|TabDDPM, ratio: 0.5\|1\|2, seed: int, force_retrain?: bool}` | `202`, `422` | Strict Pydantic enums reject invalid values; returns server-generated UUID4 `job_id`. |
| `GET` | `/api/v1/jobs` | `?limit=25` (`1–100`) | `200` | Lists recent disk-persisted jobs ordered by `created_at` descending. |
| `GET` | `/api/v1/status/{job_id}` | Path UUID | `200`, `404` | Strict `uuid.UUID()` check before disk access; returns status + metrics + `pdf_note`. |
| `GET` | `/api/v1/download/{job_id}/csv` | Path UUID | `200`, `404`, `409` | `404` unknown/invalid UUID; `409` if `queued`, `running`, or `failed`. |
| `GET` | `/api/v1/download/{job_id}/report` | `?format=auto\|html\|pdf` | `200`, `404`, `409` | `auto` serves PDF when available, else HTML with `X-PDF-Available: false`. Explicit `format=pdf` returns `409` if PDF unavailable. |
| `GET` | `/api/v1/benchmark/summary` | — | `200` | Returns V1+V2 tables, disclaimers, threat model, limitations, and figure list. |
| `GET` | `/api/v1/benchmark/figures/{filename}` | PNG filename | `200`, `404` | Strict allowlist of `*.png` files in `reports/figures/` (blocks path traversal). |

---

## 7. Streamlit Dashboard Architecture (V3)

`ui/app.py` communicates **exclusively** with the FastAPI backend over HTTP using `API_URL` (default `http://127.0.0.1:8000`). It contains zero imports from `src/` and performs zero filesystem reads of `data/` or `reports/`.

| Tab | Primary Content | API Calls Used | Caching |
| :--- | :--- | :--- | :--- |
| **Results** | V1+V2 master leaderboard, paired win/loss table, PR-AUC & seed-slope PNGs, model card expander | `/api/v1/benchmark/summary`, `/figures/{name}` | `st.cache_data(ttl=60)` / `ttl=300` |
| **Fidelity** | Generator fidelity table, drift floor KPI metrics, interactive Plotly bar chart vs. drift floor, KS/TVD/heatmap PNGs | Same cached summary + figures | Cached |
| **Utility** | Side-by-side Augmentation vs. TSTR tables, Plotly TSTR vs. TRTR bar chart (`mean ± std`), Pareto & tradeoff PNGs | Same cached summary + figures | Cached |
| **Privacy** | Prominent non-compliance disclaimer & **MIA Threat Model**, Plotly DCR/MIA boxplot (`0.50` / `0.60` lines), ROC & DCR density PNGs, limitations expander | Same cached summary + figures | Cached |
| **Downloads** | Job form (`generator`, `ratio`, `seed`, `force_retrain`), UUID tracker with optional auto-poll, CSV + HTML/PDF download buttons, recent jobs table | `POST /generate`, `GET /status/{id}`, `GET /download/{id}/{csv,report}`, `GET /jobs` | Uncached (live) |

---

## 8. Security, Reliability & Operational Constraints

| Control | Implementation | Threat / Failure Mitigated |
| :--- | :--- | :--- |
| **Localhost-only binding** | `API_HOST=127.0.0.1`, `API_PORT=8000` default in `api/main.py` | Prevents unintended network exposure (no authentication implemented). |
| **Strict input validation** | `GeneratorEnum`, `RatioEnum`, `seed >= 0`, `uuid.UUID()` check + resolved-parent assertion in `_job_dir()` / `resolve_artifact_path()` | Rejects invalid parameters (`422`) and prevents path traversal (`404`). |
| **Figure allowlisting** | `_allowed_figures()` intersects requested filename against existing top-level `*.png` files | Prevents arbitrary file read via `/benchmark/figures/{filename}`. |
| **XSS prevention** | Jinja2 `Environment(autoescape=True)` in `report_generator.py` | Neutralizes HTML/script injection in titles, job IDs, or metric values. |
| **Single-GPU serialization** | Single daemon worker thread + `queue.Queue` in `JobManager` | Prevents concurrent CUDA OOM crashes on `4 GB` VRAM hardware. |
| **Windows atomic JSON safety** | `threading.RLock` + unique `.tmp` name + 5× `PermissionError` backoff retry on `os.replace()` | Fixes Windows `WinError 5` sharing violations during concurrent status polling. |
| **Legal & license governance** | Embedded `KAGGLE_DATA_NOTICE`, `SDV_LICENSE_NOTICE`, and `NO_COMPLIANCE_DISCLAIMER` | Prevents accidental compliance mislabeling or unreviewed redistribution. |

---

## 9. Storage Layout, Caching & Reproducibility

* **Config-hash resume caching:** Both `src/run_benchmark.py` and `src/run_benchmark_v2.py` hash active hyperparameters and write per-cell JSONs (`cells/`) and generator pool Parquets (`cache/`) so interrupted multi-hour GPU runs resume seamlessly without recomputing completed seeds.
* **Nested ratio slicing:** Each `(generator, seed)` trains **once** at `2×` (`23,976` fraud rows) and slices nested subsets (`0.5× ⊂ 1× ⊂ 2×`), cutting generator compute time roughly in half and removing sampling variance across ratios.
* **SQLite MLflow tracking:** Uses `sqlite:///mlruns/mlflow.db` (compatible with MLflow `3.19.0`, avoiding deprecated plain-filesystem stores) with separate experiments `synfra-ieee-cis-v1` and `synfra-ieee-cis-v2`.
* **Local run commands:**
  ```powershell
  # Start FastAPI backend (localhost default)
  .\.venv\Scripts\python.exe -m api.main

  # Start Streamlit dashboard (separate terminal)
  $env:API_URL="http://127.0.0.1:8000"
  .\.venv\Scripts\streamlit.exe run ui/app.py

  # Regenerate standalone V1+V2 HTML audit report
  .\.venv\Scripts\python.exe -m src.evaluation.report_generator

  # Inspect MLflow experiment runs
  .\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlruns/mlflow.db
  ```

---

## 10. Verification & Test Architecture

Every module is covered by fast, deterministic `pytest` tests using synthetic fixtures (`make_fixture()`), mocks, or temporary directories — requiring **no Kaggle data and no heavy GPU jobs**:

| Test File | Tests | Key Architectural Invariants Verified |
| :--- | :---: | :--- |
| `tests/test_data_pipeline.py` | `9` | Left-join row invariance, `test_*.csv` rejection, integer ID/DT protection, strict `<` split & ties, 30–50 feature cap, `|corr| > 0.95` dedup, frequency encoding, zero val/test leakage, `schema.json` contract. |
| `tests/test_classifiers.py` | `4` | Val-only thresholds, unreachable precision returns `None`, fixed `class_weights`, exact `SMOTENC` counts, equal Optuna trial budget & reproducibility. |
| `tests/test_sanity_and_generators.py` | `8` | Violation rules, `sample_valid` top-up & pre-filter pass rate, retry cap error, nested ratio slicing, batch-size resolution, fit/sample/save/load for `CTGAN`, `TVAE`, and `TabDDPM`. |
| `tests/test_privacy.py` | `4` | Deterministic disjoint 85/15 split, exact-copy memorization detection, unmemorized equal-size DCR ≈ `0.50`, dual-control reproducibility. |
| `tests/test_run_benchmark.py` | `3` | `ddof=1` formatting, smoke benchmark + cache-resume skip, paired lift aggregation. |
| `tests/test_v2_evaluation.py` | `4` | Identical vs. shifted fidelity metrics, drift floor inclusion, TSTR assembly & evaluation, distance-based MIA dual-control attack. |
| `tests/test_report_generator.py` | `2` | Jinja2 autoescaping, base64 PNG embedding, drift floor & MIA threat model presence, no false compliance phrasing, WeasyPrint-unavailable HTML fallback. |
| `tests/test_api.py` | `4` | Health & `422` enum rejection, `202` UUID submission, `404` unknown/traversal, `409` not-ready & explicit-PDF-unavailable, HTML fallback headers, disk reload persistence, single-worker serialization, failed-job handling, figure allowlist. |
| **Total** | **`38`** | **`38 / 38` passing** |

---

## 11. Known Technical Debt & Extension Path

1. **Schema provenance mismatch (minor):** `data/processed/schema.json` records `core_plus_lgbm_gain_with_corr_dedup` because it was frozen prior to migrating the ranking/classifier code to XGBoost. Regenerate only when starting a fresh cross-version benchmark (keeping V1/V2 frozen for comparability).
2. **`TabDDPM` tail clipping:** Adding optional quantile output clipping (`[-3.5, 3.5]`) or Yeo-Johnson transforms in `tabddpm.py` will directly address the `V187` Wasserstein outlier identified in [Evaluation_Report.md](Evaluation_Report.md).
3. **Production hardening (if scope expands beyond local V3):** Add authentication/TLS reverse proxy before any non-localhost binding, swap the in-process FIFO thread queue for a durable task broker (e.g., Celery/RQ + Redis), and add schema validation for user-uploaded CSVs.
4. **Formal privacy extension:** Implementing `DP-SGD` / `DP-CTGAN` with explicit $(\varepsilon, \delta)$ accounting would be required before making any formal differential-privacy claims.
5. **Minor library deprecation:** `fastapi.testclient` logs a `StarletteDeprecationWarning` favoring `httpx2` over `httpx`; `sdv 2.2.1` emits a `UserWarning` recommending `save_to_json` for metadata. Both are benign.
