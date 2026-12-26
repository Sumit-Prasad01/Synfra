# Privacy-Preserving Synthetic Fraud Data Generation on IEEE-CIS: Version 1 (MVP) Benchmark Report

**Date:** 2026-12-27  
**Repository Commit:** `1c32c2f` | **Run Config Hash:** `ba465b6e4e`  
**Dataset:** IEEE-CIS Fraud Detection (`train_transaction.csv` left-joined with `train_identity.csv`)  
**Classifier:** XGBoost `3.5.0` (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`)  
**Generator:** SDV `2.2.1` `CTGANSynthesizer` (`epochs=300`, `batch_size=1000`, `pac=10`, `log1p`/`expm1` on `TransactionAmt`)  
**Seeds:** `[42, 100, 2024]` (`mean ± std`, sample standard deviation `ddof=1`)  
**Experiment Tracking:** Local SQLite MLflow (`mlruns/mlflow.db`, experiment `synfra-ieee-cis-v1`)

---

## Executive Summary

This report evaluates whether **CTGAN-generated synthetic fraud data** improves downstream fraud detection utility over classical imbalance-handling baselines (**No Resampling**, **Class Weights**, and **SMOTENC**) under strict chronological evaluation on the IEEE-CIS Fraud Detection dataset (`590,540` transactions, `3.38%–3.90%` fraud across splits), while auditing domain validity and empirical memorization risk via **Distance to Closest Record (DCR)**.

**Key Findings (V1):**

1. **CTGAN does not outperform raw training or SMOTENC in V1.** Augmenting training fraud with CTGAN monotonically degrades test PR-AUC as augmentation ratio increases: **`-0.0133 ± 0.0077`** (`0.5×`), **`-0.0226 ± 0.0070`** (`1×`), and **`-0.0243 ± 0.0121`** (`2×`) relative to raw training (`none`: `0.4873 ± 0.0066`), losing on **0/3 seeds** at every ratio. A negative result for a generative model is a valid empirical finding and motivates the stronger generators and fidelity diagnostics planned for Version 2.
2. **SMOTENC (`0.5×`) is the strongest V1 method.** It achieves **`0.4983 ± 0.0017` PR-AUC** (`+0.0109 ± 0.0083` vs. `none`), beating `none` on **3/3 seeds** (`+0.0107`, `+0.0194`, `+0.0027`), with higher F1 (`0.4902`), higher `R@P50` (`0.5371`), and higher `R@P80` (`0.3615`) **plus** higher achieved test precision (`0.7169` vs. `0.6989`). Increasing SMOTENC past `0.5×` yields diminishing PR-AUC returns (`1×`: `0.4922`, `2×`: `0.4915`).
3. **Class Weights (`scale_pos_weight = 28.56`) reduces PR-AUC** (`0.4658 ± 0.0014`, `-0.0216 ± 0.0069`) and recall, while shifting calibration toward higher achieved test precision (`0.4007` at the val-calibrated `P50` threshold; `0.7371` at `P80`).
4. **CTGAN exhibits wider temporal generalization gaps and precision erosion.** Compared to `none` (`val → test` PR-AUC gap = `0.1200 ± 0.0015`), CTGAN widens the gap to **`0.1320–0.1419`** and drops achieved test precision at the `P80` operating threshold from **`0.6989` to `0.6450–0.6593`**. A spot-check on `TransactionAmt` (seed `42`) shows notable synthetic right-tail distortion (`mean = $216.84` vs. `$139.96` train fraud; `std = $431.39` vs. `$199.28`; `p95 = $763.21` vs. `$450.00`).
5. **No memorization signal was detected for CTGAN under DCR.** Under the **Option A** 85/15 in-time holdout diagnostic, CTGAN records **`in_time_share = 0.5032 ± 0.0147`** (all 3 seeds below the `0.60` heuristic flag) and **`exact_match_rate = 0.0000`**. By contrast, the `SMOTENC` positive control records `0.5988` in-time and `0.8640` later-period (`exact_match_rate = 0.0030`), empirically validating why equal-sized in-time controls are required to separate memorization from temporal drift.

> **Statistical caveat:** With `n = 3` random seeds on a **single** chronological test period, differences smaller than or comparable to the seed spread should be treated as inconclusive. Seed variance does not quantify uncertainty from sampling a different future time window.

> **Privacy caveat:** DCR measures empirical memorization risk against this specific nearest-neighbor distance test only. It is **not** a mathematical guarantee of privacy and does **not** establish DPDP, GDPR, or any regulatory compliance.

---

## 1. Experimental Objective & Research Questions

The V1 Minimum Viable Product (MVP) tests three concrete questions under leak-free temporal evaluation:

1. **Utility:** Does augmenting real training fraud with CTGAN (`0.5×`, `1×`, `2×`) improve held-out future PR-AUC, F1, and Recall@Fixed-Precision over `none`, `class_weights`, and `SMOTENC`?
2. **Domain Validity:** What fraction of raw (pre-filter) CTGAN samples satisfy train-derived schema bounds, integer constraints, non-negativity of `TransactionAmt`, and valid category sets?
3. **Empirical Memorization Risk:** Using equal-sized reference sets and an in-time train-period holdout control, are synthetic CTGAN fraud rows systematically closer to their training records than to unseen real fraud?

---

## 2. Dataset & Experimental Protocol

### 2.1 Chronological Data Splits

Only Kaggle's labeled `train_transaction.csv` and `train_identity.csv` were used (`test_*.csv` excluded). Tables were left-joined on `TransactionID` with verified one-to-one key uniqueness and unchanged row count (`590,540 × 434`). Rows were split strictly on `TransactionDT` values using `<` upper boundaries so identical timestamps never straddle splits (boundary ties route to the later split).

| Split | Rows | Share | Fraud Rows | Fraud Rate | Min `TransactionDT` | Max `TransactionDT` |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 354,324 | 60.00% | 11,988 | 3.3833% | 86,400 | 8,745,772 |
| `val` | 118,108 | 20.00% | 4,611 | 3.9041% | 8,745,798 | 12,192,842 |
| `test` | 118,108 | 20.00% | 4,064 | 3.4409% | 12,192,900 | 15,811,131 |

*(Strict separation holds: `8,745,772 < 8,745,798` and `12,192,842 < 12,192,900`.)*

### 2.2 Fixed 50-Feature Schema (Train-Only Fitting)

All preprocessing statistics, feature rankings, category vocabularies, frequency encodings, and schema bounds were fit strictly on `train` and verified by unit tests against aggressive corruption of `val`/`test`:

* **Excluded protected columns:** `TransactionID`, `TransactionDT`, `isFraud` (retained as exact integer columns alongside splits, never passed as features).
* **Filtering on `train`:** Dropped `74` columns with `>80%` missingness and `1` constant column (`V107`), leaving `33` core features and `291` candidate `V*` features.
* **Correlation deduplication (`|r| > 0.95`):** Applied pairwise on `train` against already-selected numeric features; `0` of the top 17 LightGBM-ranked `V*` candidates exceeded `0.95`.
* **Final 50 features (45 numeric, 5 categorical, 0 missing indicators):**
  * **Core (33):** `TransactionAmt`, `ProductCD`, `card1`–`card6`, `addr1`, `P_emaildomain`, `R_emaildomain`, `C1`–`C14`, `D1`, `D2`, `D3`, `D4`, `D5`, `D10`, `D11`, `D15`.
  * **Top `V*` by train-only gain (17):** `V258` (`83,782.8`), `V294` (`22,038.8`), `V201` (`8,727.1`), `V70` (`8,024.1`), `V283` (`6,889.5`), `V91` (`5,855.4`), `V308` (`5,841.1`), `V189` (`5,640.8`), `V62` (`4,783.3`), `V45` (`4,292.5`), `V318` (`3,332.4`), `V187` (`3,102.6`), `V30` (`3,052.4`), `V307` (`3,022.9`), `V12` (`2,896.4`), `V87` (`2,864.8`), `V296` (`2,834.7`).
* **Identifier & categorical encoding:**
  * High-cardinality IDs `card1`, `card2`, `addr1` were normalized-frequency encoded on `train` only (missing counted as its own `"__missing__"` level; unseen values mapped to `0.0`; marked `integer: false` in `schema.json`).
  * Remaining 5 categoricals (`ProductCD`: 5, `card4`: 5, `card6`: 5, `P_emaildomain`: 60, `R_emaildomain`: 61) use `"__missing__"` / `"__unknown__"` sentinels in the readable Parquet view (generators/fidelity) and train-only ordinal codes in the encoded Parquet view (classifiers).
  * Other numeric columns were train-median imputed.
* **Provenance note:** `data/processed/schema.json` was generated during Phase 1.1 using deterministic LightGBM gain (`seed=42`) prior to migrating the codebase exclusively to XGBoost. All V1 methods share this exact frozen 50-feature schema.

### 2.3 Method Matrix & Fair Tuning Protocol

* **8 configurations × 3 seeds = 24 cells (600 XGBoost fits):**
  * `none`: raw `train` (`354,324` rows, `scale_pos_weight = 1.0`).
  * `class_weights`: raw `train` with fixed `scale_pos_weight = n_neg / n_pos = 28.5566` (not tuned).
  * `smotenc` (`0.5×`, `1×`, `2×`): train-only `SMOTENC` adding exactly `round(r × 11,988)` new fraud rows (`+5,994`, `+11,988`, `+23,976`) while preserving discrete integer category codes (`scale_pos_weight = 1.0`).
  * `ctgan` (`0.5×`, `1×`, `2×`): SDV `2.2.1` `CTGANSynthesizer` fit **once per seed** on 100% of `train` fraud rows (`11,988 × 50`, excluding protected columns), sampling `2.0×` (`23,976` rows) with nested slices (`0.5× ⊂ 1× ⊂ 2×`), appended with `isFraud = 1` (`scale_pos_weight = 1.0`).
* **SDV `2.2.1` configuration:** Explicit `Metadata` built from `schema.json`, `log1p`/`expm1` transform on `TransactionAmt`, whole-number `integer: true` columns passed as `int64` to preserve native integer rounding, `epochs=300`, `batch_size=1000`, `pac=10`, `generator_dim=(256, 256)`, `discriminator_dim=(256, 256)`, `enforce_min_max_values=True`, `enforce_rounding=True`, TF32/cuDNN benchmark enabled.
* **Equal-budget tuning:** Every cell ran **25 Optuna trials** (`TPESampler(seed=seed)`) optimizing **real `val` average precision (`aucpr`)** with identical search space (`learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `gamma`), `num_boost_round=2000`, `early_stopping_rounds=50`, and reusable `xgb.DMatrix` buffers.
* **Thresholding:** Optimal F1 threshold and target-precision thresholds (`P50`, `P80`) were calibrated strictly on `val` and applied unchanged to `test`. Actual achieved test precision is reported alongside recall to surface calibration drift.

### 2.4 Hardware & Compute Summary

* **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM), 12 logical CPU cores, `19.73 GB` RAM, Python `3.12.9`, PyTorch `2.16.0+cu132`, XGBoost `3.5.0`.
* **Total V1 runtime (`ba465b6e4e`):** **`124.17 min` (~2.07 hrs)**
  * XGBoost GPU tuning (24 cells × 25 trials = 600 fits): **`94.22 min`** (~`9.4s`/trial average).
  * CTGAN GPU training (3 utility fits: `315.7s`, `315.7s`, `314.1s`; 3 Option A privacy fits: `301.5s`, `261.9s`, `288.1s`): **`29.95 min`** total.
  * Peak CTGAN VRAM: **`77.9–78.7 MB`** / `4,096 MB`.

---

## 3. Main Results

### 3.1 Aggregated Multi-Seed Table (`mean ± std`, `ddof=1`, `n = 3`)

| Method | PR-AUC | Lift vs `none` | Win Rate vs `none` | F1 (val thr) | R@P50 (Test Prec) | R@P80 (Test Prec) | Pre-filter Sanity | DCR In-Time | DCR Later | Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | `0.4873 ± 0.0066` | `0.0000 ± 0.0000` | — | `0.4767 ± 0.0073` | `0.5235 ± 0.0046` (`0.3775 ± 0.0012`) | `0.3523 ± 0.0044` (`0.6989 ± 0.0234`) | NA | NA | NA | NA |
| `class_weights` | `0.4658 ± 0.0014` | `-0.0216 ± 0.0069` | `0/3` | `0.4715 ± 0.0009` | `0.4808 ± 0.0040` (`0.4007 ± 0.0052`) | `0.3408 ± 0.0002` (`0.7371 ± 0.0034`) | NA | NA | NA | NA |
| **`smotenc_0.5x`** | **`0.4983 ± 0.0017`** | **`+0.0109 ± 0.0083`** | **`3/3`** | `0.4902 ± 0.0036` | **`0.5371 ± 0.0036`** (`0.3785 ± 0.0040`) | `0.3615 ± 0.0078` (`0.7169 ± 0.0105`) | NA | NA | NA | NA |
| `smotenc_1x` | `0.4922 ± 0.0067` | `+0.0049 ± 0.0028` | **`3/3`** | `0.4864 ± 0.0053` | `0.5331 ± 0.0059` (`0.3795 ± 0.0054`) | `0.3608 ± 0.0088` (`0.6988 ± 0.0154`) | NA | NA | NA | NA |
| `smotenc_2x` | `0.4915 ± 0.0081` | `+0.0042 ± 0.0028` | **`3/3`** | **`0.4911 ± 0.0043`** | `0.5350 ± 0.0040` (`0.3609 ± 0.0307`) | **`0.3711 ± 0.0059`** (`0.7072 ± 0.0145`) | NA | NA | NA | NA |
| `ctgan_0.5x` | `0.4740 ± 0.0061` | `-0.0133 ± 0.0077` | `0/3` | `0.4696 ± 0.0081` | `0.5223 ± 0.0041` (`0.3397 ± 0.0295`) | `0.3538 ± 0.0065` (`0.6593 ± 0.0109`) | `1.0000 ± 0.0000` | `0.5032 ± 0.0147` | `0.5848 ± 0.0103` | `0.0000 ± 0.0000` |
| `ctgan_1x` | `0.4647 ± 0.0017` | `-0.0226 ± 0.0070` | `0/3` | `0.4605 ± 0.0050` | `0.5180 ± 0.0137` (`0.3421 ± 0.0369`) | `0.3552 ± 0.0047` (`0.6509 ± 0.0103`) | `1.0000 ± 0.0000` | `0.5032 ± 0.0147` | `0.5848 ± 0.0103` | `0.0000 ± 0.0000` |
| `ctgan_2x` | `0.4631 ± 0.0091` | `-0.0243 ± 0.0121` | `0/3` | `0.4639 ± 0.0105` | `0.5171 ± 0.0047` (`0.3380 ± 0.0353`) | `0.3521 ± 0.0139` (`0.6450 ± 0.0108`) | `1.0000 ± 0.0000` | `0.5032 ± 0.0147` | `0.5848 ± 0.0103` | `0.0000 ± 0.0000` |

### 3.2 Temporal Generalization Gap (`val` AP vs. `test` PR-AUC)

| Method | `val` AP (`mean ± std`) | `test` PR-AUC (`mean ± std`) | Gap (`val − test`) |
|---|---:|---:|---:|
| `none` | `0.6073 ± 0.0061` | `0.4873 ± 0.0066` | `0.1200 ± 0.0015` |
| `class_weights` | `0.5823 ± 0.0016` | `0.4658 ± 0.0014` | `0.1165 ± 0.0014` |
| `smotenc_0.5x` | `0.6156 ± 0.0006` | `0.4983 ± 0.0017` | **`0.1173 ± 0.0017`** |
| `smotenc_1x` | `0.6139 ± 0.0054` | `0.4922 ± 0.0067` | `0.1217 ± 0.0013` |
| `smotenc_2x` | `0.6147 ± 0.0037` | `0.4915 ± 0.0081` | `0.1232 ± 0.0044` |
| `ctgan_0.5x` | `0.6060 ± 0.0027` | `0.4740 ± 0.0061` | `0.1320 ± 0.0054` |
| `ctgan_1x` | `0.6067 ± 0.0057` | `0.4647 ± 0.0017` | **`0.1419 ± 0.0069`** |
| `ctgan_2x` | `0.6044 ± 0.0068` | `0.4631 ± 0.0091` | **`0.1413 ± 0.0037`** |

---

## 4. Diagnostic Analysis

### 4.1 Why Did CTGAN Underperform?

Three empirical signals point to **distributional mismatch / joint-structure distortion** rather than memorization or invalid values:

1. **Monotonic degradation with ratio:** Increasing synthetic CTGAN fraud from `0.5× → 1× → 2×` steadily worsens test PR-AUC (`0.4740 → 0.4647 → 0.4631`) and achieved `P80` test precision (`0.6593 → 0.6509 → 0.6450`).
2. **Widened `val → test` gap (+0.012 to +0.022):** On seed `2024`, `ctgan_1x` actually achieved higher **`val` AP** than `none` (`0.6132` vs. `0.6121`) yet collapsed to **`0.4634`** on `test` (`-0.0302` lift, gap = `0.1498`). This indicates the model exploits artifacts that stay harmless on `val` (closer in time to `train`) or marginally fit the `val` selection objective, while failing to transfer to `test`.
3. **Univariate tail distortion (`TransactionAmt` spot-check, seed `42`):**

| Subset | `n` | Mean | Std | P5 | Median (P50) | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real `train` fraud | 11,988 | `$139.96` | `$199.28` | `$13.84` | `$77.00` | `$450.00` | `$4,191.00` |
| Real later fraud (`val+test`) | 8,675 | `$162.08` | `$270.71` | `$12.36` | `$72.00` | `$654.00` | `$5,191.00` |
| CTGAN synthetic (`seed=42`) | 23,976 | **`$216.84`** | **`$431.39`** | `$14.89` | **`$95.31`** | **`$763.21`** | `$4,191.00` |

Even with `log1p`/`expm1` preprocessing, CTGAN inflated the mean by **+55%**, more than doubled the standard deviation (`2.16×`), and shifted `p95` up by **+70%**. Phase 2.2's full fidelity suite (KS, normalized Wasserstein, category TVD, correlation-matrix delta, and Real-vs-Synthetic ROC-AUC against the real drift floor) will quantify this systematically across all 50 columns.

### 4.2 Domain Sanity Check Interpretation

All three CTGAN utility pools achieved a **`1.0000`** pre-filter sanity pass rate (`null=0`, `out_of_range=0`, `negative_transaction_amt=0`, `non_integer=0`, `invalid_category=0` across `71,928` total rows), and all three Option A privacy pools also scored `1.0000`.

*Note:* Achieving `1.0000` is largely a consequence of SDV's built-in `enforce_min_max_values=True` and native integer rounding (verified after casting whole-number `integer: true` columns to `int64` prior to `fit()`). As such, sanity pass rate alone is **weak evidence** of synthetic data quality.

### 4.3 Privacy / Memorization Audit (Gower-Style DCR, Option A)

To separate **memorization** from **temporal drift** and **reference-set-size bias**, each seed ran a dedicated **85/15 diagnostic split** of train-period fraud (`members = 10,190`, `in_time_control = 1,798`) alongside the later-period unseen fraud set (`val + test = 8,675`). Equal-sized member/control subsamples (`repeats = 3`, `n_synth = 1,000`) were compared using Gower-style distance scaled on `members`' 1st–99th percentiles.

| Generator / Seed | Control Set | Ref Size | Median (Mem / Ctrl) | P5 (Mem / Ctrl) | Share Closer to Members | Exact Match | Flag (`>0.60`) |
|---|---|---:|---:|---:|---:|---:|---|
| CTGAN `seed=42` | In-time holdout | 1,798 | `0.0580` / `0.0580` | `0.0277` / `0.0274` | `0.5127` | `0.0000` | `False` |
| CTGAN `seed=100` | In-time holdout | 1,798 | `0.0629` / `0.0631` | `0.0311` / `0.0302` | `0.5107` | `0.0000` | `False` |
| CTGAN `seed=2024` | In-time holdout | 1,798 | `0.0656` / `0.0653` | `0.0328` / `0.0333` | `0.4863` | `0.0000` | `False` |
| **CTGAN Mean ± Std** | **In-time holdout** | **1,798** | — | — | **`0.5032 ± 0.0147`** | **`0.0000`** | **`0/3`** |
| CTGAN `seed=42` | Later-period (`val+test`) | 8,675 | `0.0537` / `0.0547` | `0.0216` / `0.0227` | `0.5790` | `0.0000` | `False` |
| CTGAN `seed=100` | Later-period (`val+test`) | 8,675 | `0.0575` / `0.0593` | `0.0267` / `0.0277` | `0.5967` | `0.0000` | `False` |
| CTGAN `seed=2024` | Later-period (`val+test`) | 8,675 | `0.0603` / `0.0620` | `0.0283` / `0.0310` | `0.5787` | `0.0000` | `False` |
| **CTGAN Mean ± Std** | **Later-period (`val+test`)** | **8,675** | — | — | **`0.5848 ± 0.0103`** | **`0.0000`** | **`0/3`** |
| *SMOTENC (pos. ctrl, s=42)* | *In-time holdout* | *1,798* | *`0.0202` / `0.0240`* | *`0.0013` / `0.0028`* | *`0.5988`* | *`0.0030`* | *`False`* |
| *SMOTENC (pos. ctrl, s=42)* | *Later-period (`val+test`)* | *8,675* | *`0.0100` / `0.0240`* | *`0.0003` / `0.0042`* | *`0.8640`* | *`0.0030`* | *`True`* |

**Observations:**
* Under the drift-free **in-time** control, CTGAN's median and `p5` distances to members and unseen holdouts are virtually identical (difference `< 0.001`), and `share_closer_to_members` sits right at the theoretical random-chance baseline of **`0.50`**.
* Comparing `SMOTENC` (in-time `0.5988`, later `0.8640`) against CTGAN (in-time `0.5032`, later `0.5848`) illustrates the expected **utility–privacy trade-off**: local interpolation hugs training records much more tightly (`p5 = 0.0013` vs. `0.0277–0.0328`) and generates occasional exact duplicates (`0.0030`), whereas CTGAN produces genuinely farther synthetic points — likely too diffuse to help XGBoost's decision boundary in V1.

---

## 5. Limitations & Threats to Validity

1. **Single chronological test window:** IEEE-CIS spans a single ~6-month window; 3-seed variance only captures stochasticity in tuning/resampling/generation, not market/seasonal shift across different time periods.
2. **Small seed count (`n = 3`):** For `smotenc_0.5x`, the mean lift (`+0.0109`) is only ~1.3× its sample std (`0.0083`), and per-seed lifts span `[+0.0027, +0.0194]`. Larger seed counts or paired block-bootstrap intervals on `test` would sharpen statistical confidence.
3. **Un-tuned CTGAN hyperparameters:** V1 used a single reasonable CTGAN configuration (`epochs=300`, `batch_size=1000`, `generator_dim=(256, 256)`) rather than tuning generator capacity, learning rate, or `batch_size` on `val`.
4. **No multivariate fidelity or MIA yet:** V1 evaluated utility, schema sanity, and DCR only. Joint correlation preservation, Real-vs-Synthetic propensity AUC, TSTR (both classes), and Membership Inference Attacks (MIA) are reserved for Version 2.
5. **Fixed feature schema provenance:** `schema.json` was frozen via LightGBM gain before migrating modeling to XGBoost; all methods use the exact same 50 features, so internal comparisons remain fair.
6. **Cache housekeeping:** `data/synthetic/benchmark_v1/cache/` retains two unused files from an earlier config hash (`8d95139c4d`), excluded from all tables and summaries (`ba465b6e4e`).

---

## 6. Recommendations for Version 2

1. **Run Phase 2.2 Fidelity + Drift Floor immediately on the cached V1 CTGAN pools** (`ctgan_pool_seed*_ba465b6e4e.parquet`) to diagnose which columns, categoricals, and correlation blocks CTGAN missed before launching new generator runs.
2. **Prioritize TVAE and TabDDPM (Phase 2.1):** Variational autoencoders (TVAE) and tabular diffusion models (TabDDPM) typically preserve multimodal and joint tabular correlations better than vanilla CTGAN under a 4 GB VRAM budget. Consider also testing `batch_size=500` vs. `1000` for generative fidelity on `val`.
3. **Add TSTR (Phase 2.3) & MIA with explicit threat model (Phase 2.4)** to measure standalone synthetic utility and stronger attack-based empirical privacy risk alongside DCR.

---

## Appendix A: Complete Per-Seed Results (`ba465b6e4e`, `n_trials = 25`)

| Cell | Seed | Train Rows | Best Iter | Time (s) | `val` AP | `test` PR-AUC | Lift vs `none` | Gap | F1 | R@P50 (Test Prec) | R@P80 (Test Prec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 42 | 354,324 | 494 | 197.3 | 0.6094 | 0.4880 | +0.0000 | 0.1214 | 0.4767 | 0.5258 (0.3782) | 0.3504 (0.7134) |
| `none` | 100 | 354,324 | 257 | 144.3 | 0.6005 | 0.4804 | +0.0000 | 0.1201 | 0.4693 | 0.5182 (0.3761) | 0.3492 (0.6719) |
| `none` | 2024 | 354,324 | 322 | 227.3 | 0.6121 | 0.4936 | +0.0000 | 0.1185 | 0.4839 | 0.5263 (0.3782) | 0.3573 (0.7114) |
| `class_weights` | 42 | 354,324 | 1,110 | 219.5 | 0.5831 | 0.4674 | -0.0206 | 0.1157 | 0.4717 | 0.4850 (0.3962) | 0.3410 (0.7408) |
| `class_weights` | 100 | 354,324 | 876 | 230.3 | 0.5834 | 0.4652 | -0.0152 | 0.1182 | 0.4722 | 0.4803 (0.4064) | 0.3406 (0.7366) |
| `class_weights` | 2024 | 354,324 | 1,104 | 264.3 | 0.5805 | 0.4647 | -0.0289 | 0.1157 | 0.4705 | 0.4771 (0.3995) | 0.3408 (0.7340) |
| `smotenc_0.5x` | 42 | 360,318 | 799 | 269.1 | 0.6163 | 0.4987 | +0.0107 | 0.1175 | 0.4904 | 0.5406 (0.3820) | 0.3548 (0.7254) |
| `smotenc_0.5x` | 100 | 360,318 | 669 | 213.1 | 0.6152 | 0.4997 | +0.0194 | 0.1154 | 0.4864 | 0.5372 (0.3742) | 0.3701 (0.7051) |
| `smotenc_0.5x` | 2024 | 360,318 | 1,502 | 272.3 | 0.6152 | 0.4963 | +0.0027 | 0.1189 | 0.4936 | 0.5335 (0.3794) | 0.3597 (0.7202) |
| `smotenc_1x` | 42 | 366,312 | 932 | 258.0 | 0.6169 | 0.4960 | +0.0080 | 0.1209 | 0.4891 | 0.5322 (0.3813) | 0.3706 (0.6953) |
| `smotenc_1x` | 100 | 366,312 | 225 | 154.8 | 0.6077 | 0.4844 | +0.0040 | 0.1232 | 0.4804 | 0.5276 (0.3837) | 0.3533 (0.6854) |
| `smotenc_1x` | 2024 | 366,312 | 1,571 | 297.1 | 0.6171 | 0.4962 | +0.0026 | 0.1209 | 0.4899 | 0.5394 (0.3734) | 0.3585 (0.7156) |
| `smotenc_2x` | 42 | 378,300 | 546 | 291.4 | 0.6164 | 0.4953 | +0.0073 | 0.1211 | 0.4883 | 0.5332 (0.3765) | 0.3649 (0.7196) |
| `smotenc_2x` | 100 | 378,300 | 372 | 186.1 | 0.6104 | 0.4822 | +0.0018 | 0.1283 | 0.4889 | 0.5322 (0.3256) | 0.3718 (0.6912) |
| `smotenc_2x` | 2024 | 378,300 | 707 | 286.8 | 0.6172 | 0.4971 | +0.0035 | 0.1202 | 0.4961 | 0.5396 (0.3807) | 0.3767 (0.7108) |
| `ctgan_0.5x` | 42 | 360,318 | 1,984 | 299.4 | 0.6057 | 0.4675 | -0.0206 | 0.1382 | 0.4643 | 0.5187 (0.3204) | 0.3551 (0.6488) |
| `ctgan_0.5x` | 100 | 360,318 | 938 | 215.7 | 0.6035 | 0.4751 | -0.0053 | 0.1284 | 0.4655 | 0.5214 (0.3736) | 0.3467 (0.6706) |
| `ctgan_0.5x` | 2024 | 360,318 | 662 | 215.6 | 0.6089 | 0.4795 | -0.0141 | 0.1294 | 0.4789 | 0.5268 (0.3250) | 0.3595 (0.6584) |
| `ctgan_1x` | 42 | 366,312 | 813 | 235.2 | 0.6033 | 0.4667 | -0.0213 | 0.1366 | 0.4651 | 0.5231 (0.3715) | 0.3533 (0.6419) |
| `ctgan_1x` | 100 | 366,312 | 509 | 157.0 | 0.6036 | 0.4641 | -0.0163 | 0.1395 | 0.4611 | 0.5025 (0.3541) | 0.3516 (0.6622) |
| `ctgan_1x` | 2024 | 366,312 | 1,471 | 262.0 | 0.6132 | 0.4634 | -0.0302 | 0.1498 | 0.4552 | 0.5283 (0.3007) | 0.3605 (0.6485) |
| `ctgan_2x` | 42 | 378,300 | 776 | 258.3 | 0.5968 | 0.4526 | -0.0354 | 0.1442 | 0.4517 | 0.5128 (0.3424) | 0.3361 (0.6353) |
| `ctgan_2x` | 100 | 378,300 | 1,233 | 231.3 | 0.6062 | 0.4690 | -0.0113 | 0.1372 | 0.4699 | 0.5165 (0.3709) | 0.3595 (0.6566) |
| `ctgan_2x` | 2024 | 378,300 | 1,595 | 267.0 | 0.6101 | 0.4676 | -0.0260 | 0.1425 | 0.4700 | 0.5221 (0.3007) | 0.3607 (0.6430) |

## Appendix B: Artifact References

* Processed splits & schema: `data/processed/{train,val,test}.parquet`, `data/processed/*_encoded.parquet`, `data/processed/schema.json`
* Benchmark summary tables: `data/synthetic/benchmark_v1/benchmark_v1_{cells,summary}.csv`, `data/synthetic/benchmark_v1/benchmark_v1_results.md`
* Cached CTGAN pools & privacy reports: `data/synthetic/benchmark_v1/cache/ctgan_*_ba465b6e4e.{parquet,json}`
* Per-cell JSON checkpoints: `data/synthetic/benchmark_v1/cells/*_ba465b6e4e.json`
* MLflow tracking DB: `mlruns/mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`)
* Unit & integration tests: `tests/` (`26/26` passing)
