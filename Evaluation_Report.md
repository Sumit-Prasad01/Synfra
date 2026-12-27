# Comprehensive Evaluation Report: Privacy-Preserving Synthetic Fraud Data Generation on IEEE-CIS (V1–V3)

| Field | Value |
| :--- | :--- |
| **Project** | Synfra — End-to-End Tabular Synthetic Fraud Generator & Benchmark |
| **Report Date** | 2026-12-27 |
| **Benchmark Commits** | V1: `1c32c2f` (config hash `ba465b6e4e`) \| V2: `9cc39ab` |
| **Dataset** | IEEE-CIS Fraud Detection (`590,540` transactions; `3.38%–3.90%` fraud) |
| **Schema** | Fixed 50-feature train-selected schema (`45` numeric, `5` categorical) |
| **Evaluation Seeds** | `[42, 100, 2024]` (`mean ± std`, sample std `ddof=1`) |
| **Classifier** | XGBoost `3.5.0` (`hist`, CUDA GPU, `enable_categorical=True`, `25` Optuna trials/cell) |
| **Generative Models** | `CTGAN` (SDV `2.2.1`), `TVAE` (SDV `2.2.1`), `TabDDPM` (PyTorch Gaussian + Multinomial diffusion) |
| **Tracking Backend** | Local SQLite MLflow (`mlruns/mlflow.db`: `synfra-ieee-cis-v1`, `synfra-ieee-cis-v2`) |
| **Test Suite Status** | `38 / 38` unit & integration tests passing (V1 + V2 + V3) |
| **Hardware** | NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM), 12 CPU cores, `19.73 GB` RAM |

> **Methodological & Privacy Disclaimer:** All privacy metrics reported here (`DCR`, black-box distance-based `MIA`) measure **empirical memorization risk against specific attacks only**. They are **not** mathematical guarantees of privacy and do **not** establish formal Differential Privacy, DPDP, GDPR, or any regulatory compliance. Do not label outputs as guaranteed private, anonymous, or risk-free.

> **Statistical Disclaimer:** With `n = 3` random seeds evaluated on a **single** chronological test window, differences comparable to seed spread are inconclusive. Seed variance does **not** capture uncertainty arising from future unobserved time periods.

---

## Abstract & Executive Summary

This report synthesizes the complete empirical evaluation of **Synfra** across Versions 1 and 2 (and packaged for interactive auditing in Version 3). We systematically benchmark whether modern tabular generative models (**CTGAN**, **TVAE**, **TabDDPM**) outperform classical imbalance-handling baselines (**No Resampling**, **Class Weights**, **SMOTENC**) on the **IEEE-CIS Fraud Detection** dataset under strict chronological splitting, leak-free train-only preprocessing, equal-budget hyperparameter tuning, and validation-only thresholding. Beyond downstream **augmentation utility**, we evaluate **statistical fidelity anchored to the real temporal drift floor**, **standalone replacement utility (TSTR)**, and **empirical privacy/memorization risk (DCR and black-box MIA)**.

### Five Core Findings

1. **Generative augmentation does not beat raw training or `SMOTENC` when ample real fraud exists (`11,988` rows).** Across all 9 generative augmentation cells (`0.5×`, `1×`, `2×`), test PR-AUC falls below the raw `none` baseline (`0.4873 ± 0.0066`) by **`-0.0107` to `-0.0243`**, winning **`0/3` seeds** in every case. By contrast, **`SMOTENC (0.5×)`** achieves the highest overall PR-AUC (**`0.4983 ± 0.0017`**, **`+0.0109 ± 0.0083`**, **`3/3` wins**), higher F1 (`0.4902`), and higher `R@P80` (`0.3615` at `0.7169` achieved precision). *(`TabDDPM` is the only generative model that preserves `P80` precision at `0.7034–0.7146`, whereas `CTGAN`/`TVAE` erode it to `0.6450–0.6637`.)*
2. **`TabDDPM` decisively wins standalone synthetic data replacement (TSTR).** Training XGBoost exclusively on `51,751` synthetic rows (`50,000` legit + `1,751` fraud at the real `3.384%` fraud rate, validated on real `val`), **`TabDDPM` achieves `0.3905 ± 0.0205` PR-AUC — `80.1% ± 4.4%` of full-354k TRTR (`0.4873`)**, beating **`CTGAN` (`0.2462 ± 0.0519`, `50.4%`)** by **+58.6% relative** and **`TVAE` (`0.2268 ± 0.0260`, `46.6%`)** by **+72.2% relative**.
3. **`TabDDPM` matches the real temporal drift floor on joint correlations and slashes marginal/categorical errors.** It achieves **`Corr MAE = 0.0665 ± 0.0010`** *(Frobenius `4.98`, beating the real drift floor of `0.0679` / `6.00`)*, **`Mean KS = 0.0809 ± 0.0050`**, **`Mean TVD = 0.0712 ± 0.0047`**, and **`5-fold C2ST ROC-AUC = 0.9833 ± 0.0016`**. Its elevated mean normalized Wasserstein (`0.1776`) is isolated to heavy-tailed quantile-inversion outliers (led by `V187`: `1.149` vs. drift floor `0.050`).
4. **Zero DCR memorization flags and near-random black-box MIA AUCs across all three generators.** Under the drift-free Option A **in-time control**, `MIA ROC-AUC` is `0.5026 ± 0.0023` (`CTGAN`), `0.5001 ± 0.0072` (`TVAE`), and `0.5041 ± 0.0155` (`TabDDPM`), with `DCR in-time share` in `0.4897–0.5191` and **`0.0000` exact matches** across all seeds. The `SMOTENC` positive control scores `0.5988` in-time and `0.8640` later-period (`exact_match = 0.0030`), empirically validating why an in-time holdout is mandatory to separate memorization from temporal drift.
5. **`TabDDPM` is 4.6×–6.5× faster and uses 3× less VRAM than `CTGAN`.** On a `4 GB` RTX 3050 Laptop GPU, `TabDDPM` fits `11,988` fraud rows in **`~66s`** (`26.2 MB` VRAM) and `50,000` legit rows in **`~306s`**, compared to `CTGAN` (`~315s` / `~1,410s`, `78.4 MB`) and `TVAE` (`~423s` / `~1,983s`, `33.6 MB`).

---

## Table of Contents

1. [Experimental Design & Anti-Leakage Protocol](#1-experimental-design--anti-leakage-protocol)
2. [Master Benchmark Leaderboard & Augmentation Utility (V1 + V2)](#2-master-benchmark-leaderboard--augmentation-utility-v1--v2)
3. [Statistical Fidelity vs. Real Temporal Drift Floor](#3-statistical-fidelity-vs-real-temporal-drift-floor)
4. [Standalone Replacement Utility: TSTR vs. TRTR](#4-standalone-replacement-utility-tstr-vs-trtr)
5. [Empirical Privacy & Memorization Audit (DCR & MIA)](#5-empirical-privacy--memorization-audit-dcr--mia)
6. [Compute Efficiency, Hardware Footprint & Model Card](#6-compute-efficiency-hardware-footprint--model-card)
7. [Decision Matrix & Practical Recommendations](#7-decision-matrix--practical-recommendations)
8. [Threats to Validity, Limitations & Future Work](#8-threats-to-validity-limitations--future-work)
9. [Appendices (Per-Seed Tables & Artifact Index)](#9-appendices)

---

## 1. Experimental Design & Anti-Leakage Protocol

### 1.1 Evaluation Pipeline Overview

```mermaid
flowchart LR
    RAW["IEEE-CIS Raw CSVs<br/>(train_transaction + train_identity)<br/>590,540 x 434"] --> SPLIT["Strict &lt; Chronological Split<br/>by TransactionDT"]
    SPLIT --> TR["train (60%)<br/>354,324 rows<br/>3.3833% fraud"]
    SPLIT --> VA["val (20%)<br/>118,108 rows<br/>3.9041% fraud"]
    SPLIT --> TE["test (20%, untouched)<br/>118,108 rows<br/>3.4409% fraud"]

    TR --> PREP["Train-Only Preprocessor<br/>50 features, freq-enc IDs,<br/>median impute, sentinels"]
    PREP --> AUG["Augmentation Matrix<br/>none, class_weights, SMOTENC,<br/>CTGAN, TVAE, TabDDPM<br/>(0.5x / 1x / 2x)"]
    PREP --> TSTR["TSTR Synthesis<br/>50k legit + 1,751 fraud<br/>(CTGAN, TVAE, TabDDPM)"]
    PREP --> FID["Fidelity Suite<br/>KS, Norm W, TVD, Corr, C2ST<br/>vs. Drift Floor"]
    PREP --> PRIV["Option A Privacy Audit<br/>85/15 in-time holdout + later<br/>DCR &amp; Black-Box MIA"]

    AUG --> TUNE["XGBoost GPU + 25 Optuna Trials<br/>Early stop &amp; thresholds on REAL val"]
    TSTR --> TUNE
    VA --> TUNE
    TUNE --> TE
```

### 1.2 Chronological Data Splits (Zero Temporal Overlap)

Only Kaggle's labeled `train_transaction.csv` and `train_identity.csv` were used (`test_*.csv` is strictly rejected by `loader.py`). Left-joining preserves exact row count (`590,540 × 434`). Cuts use strict `<` upper boundaries on `TransactionDT` so identical timestamps never span two splits (ties route to the later split).

| Split | Rows | Share | Fraud Rows | Fraud Rate | Min `TransactionDT` | Max `TransactionDT` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `354,324` | `60.00%` | `11,988` | `3.3833%` | `86,400` | `8,745,772` |
| `val` | `118,108` | `20.00%` | `4,611` | `3.9041%` | `8,745,798` | `12,192,842` |
| `test` | `118,108` | `20.00%` | `4,064` | `3.4409%` | `12,192,900` | `15,811,131` |

*Boundary verification:* `8,745,772 < 8,745,798` and `12,192,842 < 12,192,900`. Note the non-stationary fraud surge during `val` (`3.90%` vs. `3.38%` in `train` and `3.44%` in `test`), which directly contributes to the `~0.12` `val → test` PR-AUC gap.

![Weekly transaction volume and fraud rate across chronological splits](reports/figures/09_dataset_timeline_and_drift.png)

### 1.3 Fixed 50-Feature Schema (Fit Strictly on `train`)

* **Protected columns (never features, never float-downcast):** `TransactionID`, `TransactionDT`, `isFraud`.
* **Train-only filtering:** Dropped `74` columns with `>80%` missingness and `1` constant column (`V107`), leaving `33` core features and `291` `V*` candidates.
* **Correlation deduplication (`|r| > 0.95`):** Applied pairwise on `train` against already-selected numeric features; `0` of the top `17` ranked `V*` features exceeded `0.95`.
* **Final 50 features (`45` numeric, `5` categorical, `0` missing indicators):**
  * **Core (33):** `TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`, `P_emaildomain`, `R_emaildomain`, `C1`–`C14`, `D1`, `D2`, `D3`, `D4`, `D5`, `D10`, `D11`, `D15`.
  * **Top `V*` (17):** `V258`, `V294`, `V201`, `V70`, `V283`, `V91`, `V308`, `V189`, `V62`, `V45`, `V318`, `V187`, `V30`, `V307`, `V12`, `V87`, `V296`.
* **Encoding rules:** `card1`, `card2`, and `addr1` are normalized-frequency encoded on `train` only (missing counted as `"__missing__"`; unseen mapped to `0.0`; marked `integer: false`). Remaining `5` categoricals (`ProductCD`: 5, `card4`: 5, `card6`: 5, `P_emaildomain`: 60, `R_emaildomain`: 61) keep string sentinels (`"__missing__"`, `"__unknown__"`) in readable `*.parquet` files and train-only ordinal integers in `*_encoded.parquet`.
* **Schema provenance note:** The frozen `data/processed/schema.json` was generated in Phase 1.1 with deterministic LightGBM gain (`seed=42`) before migrating the codebase to XGBoost; it was intentionally left frozen so every V1 and V2 method compares on the exact same 50 features.

![Top 20 selected features by gain and raw training missingness](reports/figures/13_feature_missingness_and_gain.png)

### 1.4 Fair Tuning, Thresholding & Privacy Control Design

* **Equal-budget Optuna tuning:** Every cell runs `25` Optuna `TPESampler(seed=seed)` trials optimizing **real `val` `aucpr`** with identical XGBoost search space (`learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `gamma`), `num_boost_round=2000`, `early_stopping_rounds=50`.
* **Fixed class weighting:** `scale_pos_weight = n_neg / n_pos = 28.5566` for `class_weights` (`1.0` for all other cells) — never tuned by Optuna.
* **Exact integer resampling counts:** Ratio $r \in \{0.5, 1.0, 2.0\}$ adds exactly $\text{round}(r \times 11,988) \in \{5,994, 11,988, 23,976\}$ **new** synthetic fraud rows for both `SMOTENC` and deep generators (using nested slices $0.5\times \subset 1\times \subset 2\times$ from a single `2×` pool per seed).
* **Validation-only thresholding:** Optimal F1, `P50`, and `P80` thresholds are calibrated strictly on `val` and applied unchanged to `test`. Actual achieved `test` precision is always reported beside recall to reveal calibration drift.
* **Option A privacy control:** Utility benchmarks train generators on `100%` of `train` fraud (fair vs. `SMOTENC`), while privacy audits train a separate copy on a seeded `85/15` split (`members = 10,190`, `in_time_control = 1,798`) alongside `later_control = 8,675` (`val + test` fraud) so memorization is cleanly separated from temporal drift.

---

## 2. Master Benchmark Leaderboard & Augmentation Utility (V1 + V2)

### 2.1 Unified V1 + V2 Master Leaderboard (`mean ± std`, `ddof=1`, `n = 3` seeds)

| Cell | Family | Aug PR-AUC | Lift vs `none` | F1 (val thr) | R@P80 (Achieved Prec) | TSTR PR-AUC | KS | Norm W | TVD | Corr MAE | C2ST AUC | DCR In-Time | MIA In-Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`smotenc_0.5x`** | `smotenc` | **`0.4983 ± 0.0017`** | **`+0.0109 ± 0.0083`** | `0.4902 ± 0.0036` | `0.3615 ± 0.0078 (0.7169 ± 0.0105)` | NA | NA | NA | NA | NA | NA | `0.5988*` | NA |
| `smotenc_1x` | `smotenc` | `0.4922 ± 0.0067` | `+0.0049 ± 0.0028` | `0.4864 ± 0.0053` | `0.3608 ± 0.0088 (0.6988 ± 0.0154)` | NA | NA | NA | NA | NA | NA | `0.5988*` | NA |
| `smotenc_2x` | `smotenc` | `0.4915 ± 0.0081` | `+0.0042 ± 0.0028` | **`0.4911 ± 0.0043`** | **`0.3711 ± 0.0059`** `(0.7072 ± 0.0145)` | NA | NA | NA | NA | NA | NA | `0.5988*` | NA |
| `none` | `none` | `0.4873 ± 0.0066` | `0.0000 ± 0.0000` | `0.4767 ± 0.0073` | `0.3523 ± 0.0044 (0.6989 ± 0.0234)` | NA | NA | NA | NA | NA | NA | NA | NA |
| `class_weights` | `class_weights` | `0.4658 ± 0.0014` | `-0.0216 ± 0.0069` | `0.4715 ± 0.0009` | `0.3408 ± 0.0002 (0.7371 ± 0.0034)` | NA | NA | NA | NA | NA | NA | NA | NA |
| `tvae_0.5x` | `tvae` | `0.4766 ± 0.0063` | `-0.0107 ± 0.0042` | `0.4676 ± 0.0051` | `0.3513 ± 0.0027 (0.6637 ± 0.0158)` | `0.2268 ± 0.0260` | `0.1236 ± 0.0041` | `0.1454 ± 0.0163` | `0.1324 ± 0.0122` | `0.0772 ± 0.0023` | `0.9999 ± 0.0000` | `0.4897 ± 0.0094` | `0.5001 ± 0.0072` |
| **`tabddpm_0.5x`** | `tabddpm` | `0.4763 ± 0.0060` | `-0.0110 ± 0.0050` | `0.4730 ± 0.0100` | `0.3566 ± 0.0016 (0.7034 ± 0.0194)` | **`0.3905 ± 0.0205`** | **`0.0809 ± 0.0050`** | `0.1776 ± 0.0060` | **`0.0712 ± 0.0047`** | **`0.0665 ± 0.0010`** | **`0.9833 ± 0.0016`** | `0.5191 ± 0.0094` | `0.5041 ± 0.0155` |
| `tabddpm_1x` | `tabddpm` | `0.4749 ± 0.0037` | `-0.0124 ± 0.0067` | `0.4746 ± 0.0101` | `0.3558 ± 0.0028 (0.7146 ± 0.0076)` | **`0.3905 ± 0.0205`** | **`0.0809 ± 0.0050`** | `0.1776 ± 0.0060` | **`0.0712 ± 0.0047`** | **`0.0665 ± 0.0010`** | **`0.9833 ± 0.0016`** | `0.5191 ± 0.0094` | `0.5041 ± 0.0155` |
| `tvae_1x` | `tvae` | `0.4749 ± 0.0030` | `-0.0125 ± 0.0094` | `0.4718 ± 0.0044` | `0.3538 ± 0.0076 (0.6568 ± 0.0029)` | `0.2268 ± 0.0260` | `0.1236 ± 0.0041` | `0.1454 ± 0.0163` | `0.1324 ± 0.0122` | `0.0772 ± 0.0023` | `0.9999 ± 0.0000` | `0.4897 ± 0.0094` | `0.5001 ± 0.0072` |
| `ctgan_0.5x` | `ctgan` | `0.4740 ± 0.0061` | `-0.0133 ± 0.0077` | `0.4696 ± 0.0081` | `0.3538 ± 0.0065 (0.6593 ± 0.0109)` | `0.2462 ± 0.0519` | `0.1907 ± 0.0042` | **`0.1110 ± 0.0034`** | `0.1923 ± 0.0303` | `0.1114 ± 0.0016` | `1.0000 ± 0.0000` | `0.5032 ± 0.0147` | `0.5026 ± 0.0023` |
| `tabddpm_2x` | `tabddpm` | `0.4708 ± 0.0033` | `-0.0166 ± 0.0077` | `0.4739 ± 0.0108` | `0.3510 ± 0.0044 (0.7126 ± 0.0006)` | **`0.3905 ± 0.0205`** | **`0.0809 ± 0.0050`** | `0.1776 ± 0.0060` | **`0.0712 ± 0.0047`** | **`0.0665 ± 0.0010`** | **`0.9833 ± 0.0016`** | `0.5191 ± 0.0094` | `0.5041 ± 0.0155` |
| `tvae_2x` | `tvae` | `0.4639 ± 0.0038` | `-0.0234 ± 0.0051` | `0.4624 ± 0.0054` | `0.3335 ± 0.0028 (0.6598 ± 0.0118)` | `0.2268 ± 0.0260` | `0.1236 ± 0.0041` | `0.1454 ± 0.0163` | `0.1324 ± 0.0122` | `0.0772 ± 0.0023` | `0.9999 ± 0.0000` | `0.4897 ± 0.0094` | `0.5001 ± 0.0072` |
| `ctgan_1x` | `ctgan` | `0.4647 ± 0.0017` | `-0.0226 ± 0.0070` | `0.4605 ± 0.0050` | `0.3552 ± 0.0047 (0.6509 ± 0.0103)` | `0.2462 ± 0.0519` | `0.1907 ± 0.0042` | **`0.1110 ± 0.0034`** | `0.1923 ± 0.0303` | `0.1114 ± 0.0016` | `1.0000 ± 0.0000` | `0.5032 ± 0.0147` | `0.5026 ± 0.0023` |
| `ctgan_2x` | `ctgan` | `0.4631 ± 0.0091` | `-0.0243 ± 0.0121` | `0.4639 ± 0.0105` | `0.3521 ± 0.0139 (0.6450 ± 0.0108)` | `0.2462 ± 0.0519` | `0.1907 ± 0.0042` | **`0.1110 ± 0.0034`** | `0.1923 ± 0.0303` | `0.1114 ± 0.0016` | `1.0000 ± 0.0000` | `0.5032 ± 0.0147` | `0.5026 ± 0.0023` |

*\*`SMOTENC` DCR (`0.5988` in-time, `0.8640` later, `exact_match=0.0030`) is a single-seed (`seed=42`) positive control verifying the DCR audit detects close-neighbor interpolation.*  
*Note: Pre-filter sanity pass rate was `1.0000 ± 0.0000` for all 3 generators because SDV and our TabDDPM wrapper enforce train min/max bounds and integer rounding natively; sanity pass rate alone is weak evidence of distributional fidelity.*

### 2.2 Paired Win/Loss Consistency vs. `none`

| Cell | Wins vs `none` | Seed 42 Lift | Seed 100 Lift | Seed 2024 Lift | Mean Lift | Std Lift (`ddof=1`) | Consistency (`\|mean\| > std`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`smotenc_0.5x`** | **`3/3`** | `+0.0107` | `+0.0194` | `+0.0027` | **`+0.0109`** | `0.0083` | Consistent (`> spread`) |
| `smotenc_1x` | `3/3` | `+0.0080` | `+0.0040` | `+0.0026` | `+0.0049` | `0.0028` | Consistent (`> spread`) |
| `smotenc_2x` | `3/3` | `+0.0073` | `+0.0018` | `+0.0035` | `+0.0042` | `0.0028` | Consistent (`> spread`) |
| `class_weights` | `0/3` | `-0.0206` | `-0.0152` | `-0.0289` | `-0.0216` | `0.0069` | Consistent (`> spread`) |
| `tvae_0.5x` | `0/3` | `-0.0065` | `-0.0108` | `-0.0148` | `-0.0107` | `0.0042` | Consistent (`> spread`) |
| `tabddpm_0.5x` | `0/3` | `-0.0163` | `-0.0063` | `-0.0105` | `-0.0110` | `0.0050` | Consistent (`> spread`) |
| `tabddpm_1x` | `0/3` | `-0.0171` | `-0.0047` | `-0.0154` | `-0.0124` | `0.0067` | Consistent (`> spread`) |
| `tvae_1x` | `0/3` | `-0.0119` | `-0.0034` | `-0.0221` | `-0.0125` | `0.0094` | Consistent (`> spread`) |
| `ctgan_0.5x` | `0/3` | `-0.0206` | `-0.0053` | `-0.0141` | `-0.0133` | `0.0077` | Consistent (`> spread`) |
| `tabddpm_2x` | `0/3` | `-0.0210` | `-0.0076` | `-0.0210` | `-0.0166` | `0.0077` | Consistent (`> spread`) |
| `tvae_2x` | `0/3` | `-0.0205` | `-0.0205` | `-0.0293` | `-0.0234` | `0.0051` | Consistent (`> spread`) |
| `ctgan_1x` | `0/3` | `-0.0213` | `-0.0163` | `-0.0302` | `-0.0226` | `0.0070` | Consistent (`> spread`) |
| `ctgan_2x` | `0/3` | `-0.0354` | `-0.0113` | `-0.0260` | `-0.0243` | `0.0121` | Consistent (`> spread`) |

### 2.3 Visual Analysis — Augmentation, Drift Gap, Calibration & Thresholds

![Augmentation PR-AUC benchmark across 3 seeds](reports/figures/01_augmentation_pr_auc.png)

![Temporal val-to-test gap and paired lift vs none](reports/figures/02_val_test_gap_and_lift.png)

![Val-calibrated P50 and P80 recall-precision operating tradeoff](reports/figures/03_recall_precision_tradeoff.png)

![Paired seed-by-seed PR-AUC consistency slope chart](reports/figures/14_seed_consistency_slope.png)

![Untouched test PR curves and 10-quantile-bin calibration curves](reports/figures/15_pr_and_calibration_curves.png)

**Diagnostic takeaways:**
* **Monotonic degradation:** Scaling deep synthetic fraud from `0.5× → 2×` steadily worsens PR-AUC for every generator, with `TabDDPM` degrading most gently (`-0.0110 → -0.0166`) vs. `CTGAN` (`-0.0133 → -0.0243`) and `TVAE` (`-0.0107 → -0.0234`).
* **Calibration collapse under `class_weights`:** Setting `scale_pos_weight = 28.56` pushes predicted probabilities far upward off the reliability diagonal (`15_pr_and_calibration_curves.png`), harming both ranking (`PR-AUC = 0.4658`) and F1 (`0.4715`).
* **Threshold transfer:** `CTGAN` widens the `val → test` gap to `0.1320–0.1419` (vs. `none` `0.1200`) and drops `P80` test precision to `0.6450–0.6593`, whereas `TabDDPM` maintains `0.7034–0.7146` and a tighter gap (`0.1241–0.1275`).

---

## 3. Statistical Fidelity vs. Real Temporal Drift Floor

### 3.1 Metric Definitions

Every synthetic fraud pool (`23,976` rows/seed) is compared against held-out later-period real fraud (`val + test = 8,675` rows). Because fraud shifts naturally over time, all metrics are anchored to the **real temporal drift floor** (`real train` fraud vs. `real later` fraud):

* **Two-sample KS:** $D = \sup_x |F_{\text{real}}(x) - F_{\text{synth}}(x)|$ (lower is better; median/quantile-sensitive).
* **Std-normalized 1D Wasserstein:** $W_1(P_{\text{real}}, P_{\text{synth}}) / \sigma_{\text{real}}$ (lower is better; tail-sensitive).
* **Categorical TVD:** $\mathrm{TVD}(P, Q) = \frac{1}{2} \sum_{c} |p(c) - q(c)|$ over the category union (lower is better).
* **Correlation Matrix Delta:** Mean Absolute Error (`Corr MAE`) and Frobenius norm of Pearson correlation differences across all numeric features (lower is better).
* **C2ST ROC-AUC:** 5-fold stratified XGBoost binary classifier distinguishing real later fraud from synthetic fraud (`0.50` = indistinguishable; real temporal drift floor is **`0.8597`**).

### 3.2 Aggregate Fidelity Table (`mean ± std`, `ddof=1`, `n = 3`)

| Source | Mean KS ↓ | Mean Norm. Wasserstein ↓ | Mean Categorical TVD ↓ | Corr MAE ↓ (Frob, s=42) | 5-Fold C2ST ROC-AUC ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ***Real Drift Floor (`train vs. later`)*** | **`0.0300 ± 0.0000`** | **`0.0700 ± 0.0000`** | **`0.0478 ± 0.0000`** | **`0.0679 ± 0.0000`** *(6.00)* | **`0.8597 ± 0.0008`** |
| `ctgan` | `0.1907 ± 0.0042` | **`0.1110 ± 0.0034`** | `0.1923 ± 0.0303` | `0.1114 ± 0.0016` *(9.59)* | `1.0000 ± 0.0000` |
| `tvae` | `0.1236 ± 0.0041` | `0.1454 ± 0.0163` | `0.1324 ± 0.0122` | `0.0772 ± 0.0023` *(5.90)* | `0.9999 ± 0.0000` |
| **`tabddpm`** | **`0.0809 ± 0.0050`** | `0.1776 ± 0.0060` | **`0.0712 ± 0.0047`** | **`0.0665 ± 0.0010`** *(4.98)* | **`0.9833 ± 0.0016`** |

### 3.3 Categorical TVD Breakdown (`seed=42`) & Outlier Root-Cause

| Categorical Column | Drift Floor | `ctgan` | `tvae` | **`tabddpm`** |
| :--- | ---: | ---: | ---: | ---: |
| `ProductCD` (5 levels) | `0.0599` | `0.1846` | **`0.0584`** | `0.0882` |
| `card4` (5 levels) | `0.0468` | `0.1196` | `0.2023` | **`0.0816`** |
| `card6` (5 levels) | `0.0484` | `0.1382` | **`0.0214`** | `0.0331` |
| `P_emaildomain` (60 levels) | `0.0446` | `0.2333` | `0.2895` | **`0.1064`** |
| `R_emaildomain` (61 levels) | `0.0390` | `0.2153` | `0.1368` | **`0.0724`** |

**Root-cause diagnosis — `TabDDPM` Wasserstein anomaly vs. `CTGAN` tail shift:**
* **`TabDDPM` (`mean_w_norm = 0.1776`):** Dominated by a few heavy-tailed discrete columns (`V187`: `w = 1.149` vs. floor `0.050`, while `KS = 0.120`; `V70`: `0.459`; `V91`: `0.446`; `V30`: `0.415`; `C5`: `0.394`; `V294`: `0.320`). `QuantileTransformer(output_distribution="normal")` amplifies tiny Gaussian noise near extreme quantiles into large raw L1 Wasserstein errors upon inverse transform.
* **`TVAE` (`mean_w_norm = 0.1454`):** Classic Gaussian-latent smoothing over discrete ID frequency columns (`card5`: `w = 0.541`, `card1`: `0.482`, `D11`: `0.414`, `card2`: `0.368`).
* **`CTGAN` (`TransactionAmt` spot-check, `seed=42`):** Even with `log1p`/`expm1`, CTGAN inflated mean fraud amount from **`$139.96` → `$216.84` (+55%)**, std from **`$199.28` → `$431.39` (2.16×)**, and P95 from **`$450.00` → `$763.21` (+70%)**, while distorting cross-feature correlations (`Frob = 9.59` vs. floor `6.00`).

### 3.4 Visual Analysis — Fidelity Diagnostics

![Aggregate statistical fidelity vs real temporal drift floor](reports/figures/04_fidelity_vs_drift_floor.png)

![Categorical TVD breakdown and worst numeric Wasserstein outliers](reports/figures/05_fidelity_categorical_and_outliers.png)

![TransactionAmt log-scale ECDF and correlation matrix error heatmaps](reports/figures/08_amt_ecdf_and_corr_error.png)

![Complete 50-feature KS and TVD heatmap](reports/figures/10_full_50feature_ks_heatmap.png)

---

## 4. Standalone Replacement Utility: TSTR vs. TRTR

In TSTR (**Train on Synthetic, Test on Real**), XGBoost trains exclusively on `51,751` fully synthetic rows (`50,000` synthetic legitimate + `1,751` synthetic fraud matching the real `3.384%` train fraud rate). **Protocol disclosure:** Hyperparameter tuning, early stopping, and threshold selection use **real `val`** (`val_is_real = True`), and evaluation uses the untouched real `test` set. The TRTR reference (`none`) trains on all `354,324` real `train` rows (~`6.8×` larger than the synthetic set).

| Generator | Legit Subsample | Total Synth Rows | TSTR PR-AUC | TRTR PR-AUC (Full 354k) | TSTR / TRTR Ratio | TSTR F1 |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| `ctgan` | `50,000` | `51,751` | `0.2462 ± 0.0519` | `0.4873 ± 0.0066` | `0.5042 ± 0.0998` | `0.3062 ± 0.0545` |
| `tvae` | `50,000` | `51,751` | `0.2268 ± 0.0260` | `0.4873 ± 0.0066` | `0.4660 ± 0.0594` | `0.3081 ± 0.0424` |
| **`tabddpm`** | **`50,000`** | **`51,751`** | **`0.3905 ± 0.0205`** | `0.4873 ± 0.0066` | **`0.8013 ± 0.0435`** | **`0.4045 ± 0.0353`** |

**Interpretation:** Joint correlation preservation (`Corr MAE = 0.0665`) and accurate categorical modeling (`TVD = 0.0712`) translate directly into standalone utility: **`TabDDPM` retains 80.1% of full-354k TRTR performance** with low seed variance (`R@P80 = 0.243–0.292` at `0.718–0.752` achieved precision), whereas `CTGAN` collapses on `seed=100` (`R@P80 = 0.000`) and `TVAE` stalls at `0.2268`.

![TSTR vs full-354k TRTR utility, compute efficiency, and peak VRAM](reports/figures/06_tstr_vs_trtr.png)

![Pareto summary: utility vs fidelity, speed, and DCR](reports/figures/12_pareto_utility_fidelity_speed.png)

---

## 5. Empirical Privacy & Memorization Audit (DCR & MIA)

> **Explicit MIA Threat Model:** *Attacker holds the released synthetic dataset and the feature schema, has candidate real fraud records, and infers whether each was used to train the generator. No model weights or training access.*

> **Interpretation Note:** *AUC near `0.50` means this specific distance-based attack did no better than random guessing. It is **not** a guarantee of privacy.*

### 5.1 Distance Formulation & Controls

Gower-style normalized distance between record $a$ and record $b$ over $d = d_{\text{num}} + d_{\text{cat}}$ features ($50$):

$$D(a, b) = \frac{1}{d} \left[ \sum_{j \in \mathcal{N}} \min\!\left(\frac{|a_j - b_j|}{s_j}, 1\right) + \sum_{k \in \mathcal{C}} \mathbb{I}[a_k \neq b_k] \right]$$

where $s_j$ is the 1st–99th percentile range (fit on `members` for DCR, and strictly on the **released synthetic dataset** for black-box MIA). All comparisons use **equal-sized** reference sets (`members = 10,190`, `in_time_control = 1,798`, `later_control = 8,675`, `n_synth = 1,000`, `repeats = 3`). Heuristic memorization flag triggers when `share_closer_to_members > 0.60`.

### 5.2 Aggregate Privacy Table (`mean ± std`, `ddof=1`, `n = 3`)

| Generator / Control | DCR In-Time Share | Flagged (`>0.60`) | DCR Later Share | Exact Match Rate | **MIA AUC (In-Time, Primary)** | MIA AUC (Later, Secondary) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *`smotenc` (pos. control, s=42)* | *`0.5988`* | *near threshold* | *`0.8640`* | *`0.0030`* | *NA* | *NA* |
| `ctgan` | `0.5032 ± 0.0147` | `0/3` | `0.5848 ± 0.0103` | `0.0000 ± 0.0000` | **`0.5026 ± 0.0023`** | `0.5149 ± 0.0032` |
| `tvae` | `0.4897 ± 0.0094` | `0/3` | `0.5507 ± 0.0022` | `0.0000 ± 0.0000` | **`0.5001 ± 0.0072`** | `0.5169 ± 0.0049` |
| `tabddpm` | `0.5191 ± 0.0094` | `0/3` | `0.5996 ± 0.0161` | `0.0000 ± 0.0000` | **`0.5041 ± 0.0155`** | `0.5190 ± 0.0025` |

![Privacy audit summary: DCR share and black-box MIA ROC-AUC](reports/figures/07_privacy_dcr_and_mia.png)

![Raw Option A Gower DCR distance distributions and left-tail check](reports/figures/11_dcr_distance_distributions.png)

![Full and low-FPR black-box distance-based MIA ROC curves](reports/figures/16_mia_roc_curves.png)

**Interpretation:** Every generative model sits tightly around random chance (`0.50`) on the drift-free in-time control for both DCR and MIA, with zero exact copies. `TabDDPM`'s slightly elevated `later_share` (`0.5996`, seed `100` at `0.6180`) mirrors the temporal drift between `train` and `later` rather than training-set copying — confirmed by its drift-free in-time DCR (`0.5191`) and MIA (`0.5041`).

---

## 6. Compute Efficiency, Hardware Footprint & Model Card

| Parameter | Value |
| :--- | :--- |
| **Python / OS** | `3.12.9` / `Windows-11-10.0.26300-SP0` |
| **GPU / CUDA** | `NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)` / PyTorch `2.16.0+cu132` (`cuda=True`) |
| **Core ML Libraries** | XGBoost `3.5.0`, SDV `2.2.1`, Optuna `5.1.0`, imbalanced-learn `0.14.2`, MLflow `3.19.0` |
| **CTGAN Config** | `epochs=300`, `bs=1000`, `pac=10`, `G/D=(256,256)`, `log1p(TransactionAmt)` \| Fraud `~315s`, Legit `~1,410s`, VRAM `78.4 MB` |
| **TVAE Config** | `epochs=300`, `bs=500`, `emb=128`, `enc/dec=(128,128)`, `loss_factor=2` \| Fraud `~423s`, Legit `~1,983s`, VRAM `33.6 MB` |
| **TabDDPM Config** | `T=500` cosine, `epochs=250`, `bs=512`, `lr=1e-3`, MLP `(256,512,512,256)`, `QuantileTransformer` \| Fraud **`~66s`**, Legit **`~306s`**, VRAM **`26.2 MB`** |
| **V1 Total Tuning Time** | `94.2 min` (`24` cells, `600` XGBoost GPU fits) |
| **V2 New Aug Tuning Time** | `74.3 min` (`18` cells, `450` XGBoost GPU fits) |
| **V2 TSTR Legit Gen Time** | `184.9 min` (`9` fits, `50k` rows each — `TVAE: 99.1m`, `CTGAN: 70.5m`, `TabDDPM: 15.3m`) |
| **MLflow Store** | `sqlite:///mlruns/mlflow.db` (`synfra-ieee-cis-v1`, `synfra-ieee-cis-v2`) |

---

## 7. Decision Matrix & Practical Recommendations

```mermaid
flowchart TD
    START["Goal on IEEE-CIS<br/>(50-feature schema)"] --> Q1{"Do you have full real<br/>training data available?"}
    Q1 -->|Yes: Maximize PR-AUC| A["Use SMOTENC (0.5x)<br/>PR-AUC 0.4983 (+0.0109, 3/3 wins)<br/>Watch closer DCR (0.5988, 0.3% exact)"]
    Q1 -->|No: Standalone synthetic data| B["Use TabDDPM<br/>TSTR PR-AUC 0.3905 (80.1% of TRTR)<br/>Corr MAE 0.0665, 66s/306s, MIA 0.5041"]
    Q1 -->|Need zero-drift reference| C["Use Raw Training (none)<br/>PR-AUC 0.4873, Val-&gt;Test Gap 0.1200<br/>Avoid class_weights (-0.0216)"]
```

| Use Case | Recommended Choice | Quantitative Justification |
| :--- | :--- | :--- |
| **Best real-data fraud detection** | **`SMOTENC (0.5×)`** | Best PR-AUC (`0.4983 ± 0.0017`, `3/3` wins), `F1 = 0.4902`, `R@P80 = 0.3615 (0.7169 prec)`. *(Note: higher proximity to train records.)* |
| **Best standalone synthetic dataset (TSTR / demos)** | **`TabDDPM`** | `0.3905` TSTR PR-AUC (**+59%–72%** over CTGAN/TVAE), matches drift floor on correlations (`0.0665`), `4.6×–6.5×` faster, `26.2 MB` VRAM, `0.0000` exact matches. |
| **Not recommended as configured** | `class_weights`, `CTGAN`, `TVAE` | `class_weights` degrades PR-AUC (`-0.0216`) and miscalibrates probabilities; `CTGAN`/`TVAE` lag severely on TSTR (`0.2462`/`0.2268`), fidelity, and runtime. |

---

## 8. Threats to Validity, Limitations & Future Work

1. **Single test window & `n = 3` seeds:** Multi-window rolling-origin evaluation is needed to quantify cross-period variance beyond seed noise.
2. **TSTR sample-size gap:** Comparing `51,751` synthetic rows against a matched **`50k`-legit + `1,751`-fraud real subsample TRTR baseline** would cleanly isolate synthesis loss from sample-size loss.
3. **`TabDDPM` tail-inversion artifact:** Clipping `QuantileTransformer` normal outputs to `[-3.5, 3.5]` or substituting Yeo-Johnson/log-shift transforms on skewed discrete columns (`V187`, `V70`, `V91`, `V30`, `C5`) should sharply lower normalized Wasserstein (`0.1776`).
4. **Un-tuned generative hyperparameters:** Each generator ran a single reasonable architecture/epoch budget rather than tuning diffusion steps, VAE `loss_factor`, or CTGAN capacity on `val`.
5. **Stronger privacy attacks:** Distance-based black-box MIA cannot rule out leakage exploitable by shadow-model, likelihood-ratio (LiRA), or white-box attacks.
6. **Out of scope for V1–V3:** Formal Differential Privacy (`DP-SGD` / `DP-CTGAN`) and arbitrary user-uploaded CSV schemas.
7. **Legal & licensing constraints:** Synthetic rows derived from Kaggle IEEE-CIS should not be published without verifying competition rules. Review SDV's license terms before deploying or commercializing CTGAN/TVAE components.

---

## 9. Appendices

### Appendix A: Per-Seed TSTR Results

| Generator | Seed | Legit Fit (s) | Synth Rows | `val` AP | TSTR PR-AUC | TRTR PR-AUC | Ratio | F1 | R@P50 (Prec) | R@P80 (Prec) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctgan` | `42` | `1,449.2` | `51,751` | `0.2790` | `0.2464` | `0.4880` | `0.5049` | `0.3098` | `0.2367 (0.4172)` | `0.0869 (0.7527)` |
| `ctgan` | `100` | `1,396.2` | `51,751` | `0.2519` | `0.1941` | `0.4804` | `0.4040` | `0.2501` | `0.2367 (0.2672)` | `0.0000 (0.0000)` |
| `ctgan` | `2024` | `1,383.9` | `51,751` | `0.3537` | `0.2980` | `0.4936` | `0.6037` | `0.3588` | `0.3130 (0.2996)` | `0.1727 (0.7557)` |
| `tvae` | `42` | `1,943.6` | `51,751` | `0.3153` | `0.2320` | `0.4880` | `0.4753` | `0.3222` | `0.2657 (0.3733)` | `0.0955 (0.6760)` |
| `tvae` | `100` | `2,003.7` | `51,751` | `0.3265` | `0.2498` | `0.4804` | `0.5201` | `0.3416` | `0.2921 (0.4085)` | `0.0800 (0.5742)` |
| `tvae` | `2024` | `2,000.6` | `51,751` | `0.2769` | `0.1987` | `0.4936` | `0.4025` | `0.2604` | `0.2229 (0.2592)` | `0.0465 (0.4896)` |
| `tabddpm` | `42` | `289.5` | `51,751` | `0.4633` | `0.3669` | `0.4880` | `0.7518` | `0.3643` | `0.3947 (0.3250)` | `0.2434 (0.7326)` |
| `tabddpm` | `100` | `306.0` | `51,751` | `0.4815` | `0.4002` | `0.4804` | `0.8332` | `0.4187` | `0.4102 (0.4145)` | `0.2916 (0.7177)` |
| `tabddpm` | `2024` | `323.9` | `51,751` | `0.4810` | `0.4043` | `0.4936` | `0.8190` | `0.4305` | `0.4058 (0.4230)` | `0.2692 (0.7524)` |

### Appendix B: Per-Seed Privacy Results (Option A 85/15 Split)

| Generator | Seed | DCR In-Time Share | Flag (`>0.60`) | DCR Later Share | Exact Match | MIA In-Time AUC | MIA Later AUC |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `ctgan` | `42` | `0.5127` | `False` | `0.5790` | `0.0000` | `0.5017` | `0.5187` |
| `ctgan` | `100` | `0.5107` | `False` | `0.5967` | `0.0000` | `0.5052` | `0.5134` |
| `ctgan` | `2024` | `0.4863` | `False` | `0.5787` | `0.0000` | `0.5010` | `0.5128` |
| `tvae` | `42` | `0.5005` | `False` | `0.5527` | `0.0000` | `0.5084` | `0.5166` |
| `tvae` | `100` | `0.4853` | `False` | `0.5510` | `0.0000` | `0.4964` | `0.5219` |
| `tvae` | `2024` | `0.4832` | `False` | `0.5483` | `0.0000` | `0.4955` | `0.5122` |
| `tabddpm` | `42` | `0.5260` | `False` | `0.5880` | `0.0000` | `0.5202` | `0.5207` |
| `tabddpm` | `100` | `0.5228` | `False` | `0.6180` | `0.0000` | `0.5026` | `0.5200` |
| `tabddpm` | `2024` | `0.5083` | `False` | `0.5927` | `0.0000` | `0.4894` | `0.5161` |

### Appendix C: Artifact Index

* **Detailed milestone reports:** [reports/v1_research_report.md](reports/v1_research_report.md), [reports/v2_research_report.md](reports/v2_research_report.md)
* **Self-contained V3 audit report (HTML):** [reports/audit_report_v1_v2.html](reports/audit_report_v1_v2.html)
* **Structured tables (`reports/tables/`):** `master_leaderboard.{csv,md,tex}`, `paired_win_loss_table.{csv,md}`, `model_card_reproducibility.{csv,md}`
* **16-figure visual gallery:** [reports/figures/README.md](reports/figures/README.md)
* **Raw benchmark caches & JSONs:** `data/synthetic/benchmark_v1/`, `data/synthetic/benchmark_v2/`
* **Experiment tracking:** `mlruns/mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`)
