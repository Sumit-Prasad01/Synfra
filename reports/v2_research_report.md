# Privacy-Preserving Synthetic Fraud Data Generation on IEEE-CIS: Version 2 (Full Benchmark) Research Report

**Date:** 2026-12-27  
**Repository Commit:** `9cc39ab`  
**Dataset:** IEEE-CIS Fraud Detection (chronological split: `354,324` train / `118,108` val / `118,108` test; fixed 50-feature schema)  
**Classifier:** XGBoost `3.5.0` (`tree_method="hist"`, `device="cuda"`, `enable_categorical=True`, `25` Optuna trials/cell)  
**Generators:** `CTGAN` (SDV `2.2.1`, V1 cached pools), `TVAE` (SDV `2.2.1`), `TabDDPM` (self-contained PyTorch Gaussian + Multinomial diffusion)  
**Seeds:** `[42, 100, 2024]` (`mean ± std`, sample standard deviation `ddof=1`)  
**Experiment Tracking:** Local SQLite MLflow (`mlruns/mlflow.db`, experiment `synfra-ieee-cis-v2`)

---

## Executive Summary

Version 2 expands the V1 MVP ([`v1_research_report.md`](file:///c:/Users/sumit/OneDrive/Desktop/Code_PlayGround/Papers-Implementation/Synfra/reports/v1_research_report.md)) into a full generative benchmark comparing **CTGAN**, **TVAE**, and **TabDDPM** across **four complementary axes**: (1) **augmentation utility** (`0.5×`, `1×`, `2×`), (2) **statistical fidelity anchored to the real temporal drift floor**, (3) **standalone replacement utility (TSTR)**, and (4) **empirical privacy/memorization auditing (DCR + black-box distance-based MIA)**.

**Key Findings (V2):**

1. **No generative model beats raw training or SMOTENC when *augmenting* real training data.** All three generators score below raw `train` (`none`: `0.4873 ± 0.0066`) and below V1's leader **`smotenc_0.5x` (`0.4983 ± 0.0017`)** across all augmentation ratios (`0.5×` means: `TVAE 0.4766`, `TabDDPM 0.4763`, `CTGAN 0.4740`). However, **`TabDDPM` preserves `P80` test precision (`0.7034–0.7146`)** above `none` (`0.6989`), whereas `CTGAN` (`0.6450–0.6593`) and `TVAE` (`0.6568–0.6637`) degrade it sharply.
2. **TabDDPM decisively dominates standalone synthetic replacement (TSTR).** Training XGBoost exclusively on `51,751` fully synthetic rows (`50k` legit + `1,751` fraud matching the real `3.384%` fraud rate, validated on real `val`), **`TabDDPM` achieves `0.3905 ± 0.0205` PR-AUC — `80.1% ± 4.4%` of full-354k TRTR (`0.4873`)** — outperforming **`CTGAN` (`0.2462 ± 0.0519`, `50.4%` of TRTR)** by **+58.6% relative** and **`TVAE` (`0.2268 ± 0.0260`, `46.6%` of TRTR)** by **+72.2% relative**.
3. **TabDDPM matches the real temporal drift floor on joint correlations and vastly outperforms CTGAN/TVAE on marginal KS and categorical TVD.**
   * **Correlation MAE:** `TabDDPM 0.0665 ± 0.0010` *(Frobenius `4.98`)* — **at/below the real drift floor (`0.0679`, Frob `6.00`)**, vs. `TVAE 0.0772` and `CTGAN 0.1114` (`Frob 9.59`).
   * **Mean Categorical TVD:** `TabDDPM 0.0712 ± 0.0047` (vs. drift floor `0.0478`), `TVAE 0.1324`, `CTGAN 0.1923`.
   * **Mean KS:** `TabDDPM 0.0809 ± 0.0050` (vs. drift floor `0.0300`), `TVAE 0.1236`, `CTGAN 0.1907`.
   * **C2ST ROC-AUC (5-fold):** `TabDDPM 0.9833 ± 0.0016` (vs. drift floor `0.8597`), `TVAE 0.9999`, `CTGAN 1.0000`.
   * **Diagnostic anomaly explained:** `TabDDPM` had a higher mean std-normalized Wasserstein (`0.1776` vs. `TVAE 0.1454`, `CTGAN 0.1110`), driven primarily by a single heavy-tailed column (`V187`: `w_synth = 1.149` vs. `w_floor = 0.050`, while `KS = 0.120`) amplified by `QuantileTransformer(output_distribution="normal")` tail inversion.
4. **All three generators show near-random black-box MIA AUC and zero DCR memorization flags.** Against the drift-free **in-time control (primary)**, `MIA ROC-AUC` is `0.5026 ± 0.0023` (`CTGAN`), `0.5001 ± 0.0072` (`TVAE`), and `0.5041 ± 0.0155` (`TabDDPM`); `DCR in-time share` is `0.4897–0.5191`; and `exact_match_rate = 0.0000` across every generator and seed.
5. **TabDDPM is dramatically faster and lighter on a 4 GB GPU:** **`~66s`** per fraud fit (`26.2 MB` VRAM) and **`~306s`** per `50k` legit fit — **~4.6× faster than CTGAN** (`~1,410s`) and **~6.5× faster than TVAE** (`~1,983s`) for legit generation.

> **Statistical caveat:** With `n = 3` random seeds on a **single** chronological test window, differences comparable to seed spread are inconclusive. Seed variance does not capture uncertainty from future time windows.

> **Privacy caveat:** **AUC near `0.50` means this specific distance-based attack did no better than random guessing. It is not a guarantee of privacy.** DCR and MIA measure empirical memorization risk against specific attacks only and do **not** establish DPDP, GDPR, or any regulatory compliance.

---

## 1. Experimental Setup & Protocol

V2 reuses the exact frozen V1 splits, 50-feature schema (`data/processed/schema.json`), XGBoost GPU tuning protocol (`25` Optuna trials, `TPESampler(seed=seed)`, early stopping `50` rounds on real `val` `aucpr`, val-only F1/`P50`/`P80` thresholds), and V1 reference baselines (`none`, `class_weights`, `smotenc`, cached `ctgan` pools).

### 1.1 Generator Architectures & Hardware Budgets (RTX 3050 Laptop 4 GB)

| Generator | Library / Implementation | Key Hyperparameters | Fraud Fit (`11,988 × 50`) | Legit Fit (`50,000 × 50`) | Peak VRAM (Fraud) |
|---|---|---|---:|---:|---:|
| `CTGAN` | SDV `2.2.1` (`CTGANSynthesizer`) | `epochs=300`, `bs=1000`, `pac=10`, `G/D=(256,256)`, `log1p(TransactionAmt)`, `int64` rounding | `~315s` | `~1,410s` (`23.5m`) | `78.4 MB` |
| `TVAE` | SDV `2.2.1` (`TVAESynthesizer`) | `epochs=300`, `bs=500`, `emb=128`, `enc/dec=(128,128)`, `loss_factor=2`, `log1p(TransactionAmt)`, `int64` rounding | `~423s` | `~1,983s` (`33.0m`) | `33.6 MB` |
| **`TabDDPM`** | PyTorch (`src/models/generators/tabddpm.py`) | `T=500` cosine schedule, `epochs=250`, `bs=512`, `lr=1e-3` AdamW, MLP `(256,512,512,256)`, train-only `QuantileTransformer`, Gaussian + multinomial diffusion | **`~66s`** | **`~306s` (`5.1m`)** | **`26.2 MB`** |

### 1.2 Total New V2 Compute Time

* New augmentation XGBoost tuning (`TVAE` + `TabDDPM`, 18 cells × 25 trials = 450 GPU fits): **`74.27 min`**
* New fraud generator fits (`TVAE` + `TabDDPM`, 3 seeds each): **`24.46 min`**
* Option A privacy fits (`CTGAN`, `TVAE`, `TabDDPM`, 85/15 split × 3 seeds = 9 fits): **`35.19 min`**
* TSTR `50k` legitimate generator fits (3 generators × 3 seeds = 9 fits): **`184.94 min`** *(of which `TVAE` alone accounted for `99.1 min` and `CTGAN` for `70.5 min`; `TabDDPM` took only `15.3 min`!)*

---

## 2. Phase 2.1: Augmentation Utility Benchmark (vs. V1 Baselines)

All metrics are `mean ± std` (`ddof=1`, `n = 3`) on the untouched chronological `test` set (`118,108` rows). V1 baselines are included for direct comparison.

| Method | PR-AUC | Lift vs `none` | `val → test` Gap | F1 (val thr) | R@P50 (Test Prec) | R@P80 (Test Prec) | Pre-filter Sanity |
|---|---:|---:|---:|---:|---:|---:|---:|
| *`none` (V1)* | `0.4873 ± 0.0066` | `0.0000 ± 0.0000` | `0.1200 ± 0.0015` | `0.4767 ± 0.0073` | `0.5235 (0.3775)` | `0.3523 (0.6989)` | NA |
| *`class_weights` (V1)* | `0.4658 ± 0.0014` | `-0.0216 ± 0.0069` | `0.1165 ± 0.0014` | `0.4715 ± 0.0009` | `0.4808 (0.4007)` | `0.3408 (0.7371)` | NA |
| ***`smotenc_0.5x` (V1)*** | **`0.4983 ± 0.0017`** | **`+0.0109 ± 0.0083`** | **`0.1173 ± 0.0017`** | `0.4902 ± 0.0036` | **`0.5371 (0.3785)`** | **`0.3615 (0.7169)`** | NA |
| *`smotenc_1x` (V1)* | `0.4922 ± 0.0067` | `+0.0049 ± 0.0028` | `0.1217 ± 0.0013` | `0.4864 ± 0.0053` | `0.5331 (0.3795)` | `0.3608 (0.6988)` | NA |
| *`smotenc_2x` (V1)* | `0.4915 ± 0.0081` | `+0.0042 ± 0.0028` | `0.1232 ± 0.0044` | **`0.4911 ± 0.0043`** | `0.5350 (0.3609)` | **`0.3711 (0.7072)`** | NA |
| `ctgan_0.5x` | `0.4740 ± 0.0061` | `-0.0133 ± 0.0077` | `0.1320 ± 0.0054` | `0.4696 ± 0.0081` | `0.5223 (0.3397)` | `0.3538 (0.6593)` | `1.0000` |
| `ctgan_1x` | `0.4647 ± 0.0017` | `-0.0226 ± 0.0070` | `0.1419 ± 0.0069` | `0.4605 ± 0.0050` | `0.5180 (0.3421)` | `0.3552 (0.6509)` | `1.0000` |
| `ctgan_2x` | `0.4631 ± 0.0091` | `-0.0243 ± 0.0121` | `0.1413 ± 0.0037` | `0.4639 ± 0.0105` | `0.5171 (0.3380)` | `0.3521 (0.6450)` | `1.0000` |
| `tvae_0.5x` | `0.4766 ± 0.0063` | `-0.0107 ± 0.0042` | `0.1265 ± 0.0026` | `0.4676 ± 0.0051` | `0.5273 (0.3605)` | `0.3513 (0.6637)` | `1.0000` |
| `tvae_1x` | `0.4749 ± 0.0030` | `-0.0125 ± 0.0094` | `0.1255 ± 0.0029` | `0.4718 ± 0.0044` | `0.5268 (0.3570)` | `0.3538 (0.6568)` | `1.0000` |
| `tvae_2x` | `0.4639 ± 0.0038` | `-0.0234 ± 0.0051` | `0.1305 ± 0.0029` | `0.4624 ± 0.0054` | `0.5181 (0.3464)` | `0.3335 (0.6598)` | `1.0000` |
| `tabddpm_0.5x` | `0.4763 ± 0.0060` | `-0.0110 ± 0.0050` | `0.1265 ± 0.0055` | `0.4730 ± 0.0100` | `0.5131 (0.3664)` | `0.3566 (0.7034)` | `1.0000` |
| `tabddpm_1x` | `0.4749 ± 0.0037` | `-0.0124 ± 0.0067` | `0.1275 ± 0.0025` | `0.4746 ± 0.0101` | `0.5098 (0.3595)` | `0.3558 (0.7146)` | `1.0000` |
| `tabddpm_2x` | `0.4708 ± 0.0033` | `-0.0166 ± 0.0077` | `0.1241 ± 0.0055` | `0.4739 ± 0.0108` | `0.5012 (0.3508)` | `0.3510 (0.7126)` | `1.0000` |

**Interpretation:**
* When **`11,988` real fraud rows** are already available, appending synthetic samples from *any* unconditional deep generative model consistently adds small approximation noise near the decision boundary — **all 9 generative augmentation cells score `-0.0107` to `-0.0243` below `none`**.
* However, `TabDDPM` degrades noticeably **less** at `2×` (`-0.0166` vs. `CTGAN -0.0243`, `TVAE -0.0234`), has a much narrower `val → test` gap (`0.1241–0.1275` vs. `CTGAN 0.1320–0.1419`), and is the **only** generative model that preserves high-precision calibration (`P80` test precision `0.7034–0.7146` vs. `none` `0.6989`).
* By contrast, `SMOTENC` operates strictly inside local real neighborhoods, producing the only positive lift (`+0.0109` at `0.5×`) — though at tighter proximity to real training records (see Section 5).

*(Sanity caveat: All 3 models achieved `1.0000` pre-filter sanity pass rate because SDV and our TabDDPM wrapper enforce train min/max bounds and integer rounding natively; sanity pass rate alone is weak evidence of distribution fidelity.)*

---

## 3. Phase 2.2: Statistical Fidelity Suite vs. Real Drift Floor

Synthetic fraud pools (`23,976` rows per seed) are evaluated against held-out **later-period fraud** (`val + test = 8,675` rows). Because later-period fraud naturally shifts over time, every metric is anchored against the **real temporal drift floor** (`real train` fraud vs. `real later` fraud).

### 3.1 Aggregate Fidelity Table (`mean ± std`, `ddof=1`, `n = 3`)

| Generator | Mean KS | Mean Norm. Wasserstein | Mean Categorical TVD | Corr MAE (Frob, s=42) | 5-fold C2ST ROC-AUC |
|---|---:|---:|---:|---:|---:|
| ***Drift Floor (`real train vs later`)*** | **`0.0300 ± 0.0000`** | **`0.0700 ± 0.0000`** | **`0.0478 ± 0.0000`** | **`0.0679 ± 0.0000`** *(6.00)* | **`0.8597 ± 0.0008`** |
| `ctgan` | `0.1907 ± 0.0042` | **`0.1110 ± 0.0034`** | `0.1923 ± 0.0303` | `0.1114 ± 0.0016` *(9.59)* | `1.0000 ± 0.0000` |
| `tvae` | `0.1236 ± 0.0041` | `0.1454 ± 0.0163` | `0.1324 ± 0.0122` | `0.0772 ± 0.0023` *(5.90)* | `0.9999 ± 0.0000` |
| **`tabddpm`** | **`0.0809 ± 0.0050`** | `0.1776 ± 0.0060` | **`0.0712 ± 0.0047`** | **`0.0665 ± 0.0010`** *(4.98)* | **`0.9833 ± 0.0016`** |

### 3.2 Categorical TVD Breakdown (`seed=42`)

| Column | Drift Floor | `ctgan` | `tvae` | **`tabddpm`** |
|---|---:|---:|---:|---:|
| `ProductCD` (5 levels) | `0.0599` | `0.1846` | **`0.0584`** | `0.0882` |
| `card4` (5 levels) | `0.0468` | `0.1196` | `0.2023` | **`0.0816`** |
| `card6` (5 levels) | `0.0484` | `0.1382` | **`0.0214`** | `0.0331` |
| `P_emaildomain` (60 levels) | `0.0446` | `0.2333` | `0.2895` | **`0.1064`** |
| `R_emaildomain` (61 levels) | `0.0390` | `0.2153` | `0.1368` | **`0.0724`** |

*(Multinomial diffusion slashes TVD on high-cardinality email domains by **2.2×–3.0×** relative to CTGAN and TVAE.)*

### 3.3 Root-Cause Diagnosis: Why Did `TabDDPM` Score Higher on Mean Normalized Wasserstein?

Per-column inspection (`seed=42`) reveals that `TabDDPM` does **not** suffer from broad marginal collapse — its median-scale distribution is far tighter (`mean_ks = 0.0809` vs. `0.1907` CTGAN). Instead, a handful of heavy-tailed discrete/sparse numeric columns dominate the std-normalized 1D Wasserstein mean:

* **`TabDDPM` top Wasserstein outliers (`seed=42`):** `V187` (`w_synth = 1.149` vs. `w_floor = 0.050`, while `KS = 0.120`), `V70` (`0.459`), `V91` (`0.446`), `V30` (`0.415`), `C5` (`0.394`), `V294` (`0.320`). Because `QuantileTransformer(output_distribution="normal")` maps tiny probability mass in `[3.5, 5.0]` to extreme raw tail values on inversion, even small Gaussian noise near the boundary inflates L1 Wasserstein heavily on skewed integer columns.
* **`TVAE` top outliers (`seed=42`):** `card5` (`w_synth = 0.541`, `KS = 0.392`), `card1` (`0.482`, `KS = 0.302`), `D11` (`0.414`), `card2` (`0.368`, `KS = 0.262`) — classic VAE mode smoothing over discrete ID frequency levels.
* **`CTGAN` top outliers (`seed=42`):** `TransactionAmt` (`w_synth = 0.277`), `card2` (`0.241`), `D11` (`0.225`), `addr1` (`0.225`), `card3` (`0.218`), `C9` (`0.218`) — broad distortion across both continuous tails and correlations (`Frob = 9.59` vs. floor `6.00`).

---

## 4. Phase 2.3: TSTR Standalone Replacement Utility

TSTR trains XGBoost **exclusively on synthetic data** (`50,000` synthetic legitimate rows + `1,751` synthetic fraud rows = `51,751` total, matching the real `3.384%` train fraud rate). **Protocol disclosure:** tuning, early stopping, and thresholding use **real `val`**, and final metrics are scored on untouched **real `test`**. TRTR (`none`) uses the full `354,324` real `train` rows.

| Generator | Legit Subsample | Synthetic Rows | TSTR PR-AUC | TRTR PR-AUC (Full 354k) | TSTR / TRTR Ratio | TSTR F1 |
|---|---:|---:|---:|---:|---:|---:|
| `ctgan` | 50,000 | 51,751 | `0.2462 ± 0.0519` | `0.4873 ± 0.0066` | `0.5042 ± 0.0998` | `0.3062 ± 0.0545` |
| `tvae` | 50,000 | 51,751 | `0.2268 ± 0.0260` | `0.4873 ± 0.0066` | `0.4660 ± 0.0594` | `0.3081 ± 0.0424` |
| **`tabddpm`** | **50,000** | **51,751** | **`0.3905 ± 0.0205`** | `0.4873 ± 0.0066` | **`0.8013 ± 0.0435`** | **`0.4045 ± 0.0353`** |

**Interpretation:**
* **Massive architectural separation:** When real labels/features are replaced entirely, joint correlation fidelity (`Corr MAE = 0.0665`) and accurate categorical modeling (`TVD = 0.0712`) translate directly into downstream utility: `TabDDPM` achieves **`0.3905` PR-AUC** (and `R@P80 = 0.243–0.292` at `0.718–0.752` achieved test precision), whereas `CTGAN` suffers high seed variance (collapsing to `R@P80 = 0.000` on seed `100`) and `TVAE` stalls at `0.2268`.
* **Conservative TRTR comparison:** Because the synthetic training set (`51,751` rows) is **~6.8× smaller** than full real `train` (`354,324` rows), `TabDDPM`'s **`80.1%` retention** reflects both synthesis error *and* subsample size.

---

## 5. Phase 2.4: Privacy & Memorization Audit (DCR + Distance-Based MIA)

### Explicit MIA Threat Model
> *Attacker holds the released synthetic dataset and the feature schema, has candidate real fraud records, and infers whether each was used to train the generator. No model weights or training access.*

All distance features are scaled strictly using the **released synthetic dataset's** 1st–99th percentiles (no privileged access to `members`). Each generator used a dedicated **Option A** `85/15` split of train-period fraud (`members = 10,190`, `in_time_control = 1,798`, `later_control = 8,675`, `n_synth = 1,000`, `repeats = 3`).

| Generator | DCR In-Time Share | DCR Flag (`>0.60`) | DCR Later Share | Exact Match Rate | **MIA AUC (In-Time, primary)** | MIA AUC (Later, secondary) |
|---|---:|---|---:|---:|---:|---:|
| `ctgan` | `0.5032 ± 0.0147` | `0/3` | `0.5848 ± 0.0103` | `0.0000 ± 0.0000` | **`0.5026 ± 0.0023`** | `0.5149 ± 0.0032` |
| `tvae` | `0.4897 ± 0.0094` | `0/3` | `0.5507 ± 0.0022` | `0.0000 ± 0.0000` | **`0.5001 ± 0.0072`** | `0.5169 ± 0.0049` |
| `tabddpm` | `0.5191 ± 0.0094` | `0/3` | `0.5996 ± 0.0161` | `0.0000 ± 0.0000` | **`0.5041 ± 0.0155`** | `0.5190 ± 0.0025` |

**Interpretation:**
* Against the drift-free **in-time control (primary)**, every generator shows `MIA ROC-AUC` tightly centered around **`0.50`** (`0.5001–0.5041`), `DCR in-time share` near **`0.50`** (`0.4897–0.5191`), and **zero exact copies** (`0.0000`).
* Note `tabddpm` shows a marginally higher DCR in-time share (`0.5191` vs. `0.5032` CTGAN, `0.4897` TVAE) and later-period share (`0.5996`, with seed `100` hitting `0.6180` on the drifted later set) — consistent with generating samples much closer to the true data manifold while remaining far from exact copying.
* **Important:** *"AUC near 0.50 means this attack did no better than random guessing. It is not a guarantee of privacy."* Stronger white-box or shadow-model attacks could reveal leakage not caught by this distance-based attack.

---

## 6. Synthesis: Which Method Wins for Each Use Case?

| Use Case | Recommended Method | Evidence |
|---|---|---|
| **Maximizing fraud detection PR-AUC when real `train` is available** | **`SMOTENC (0.5×)`** | Best PR-AUC (`0.4983 ± 0.0017`, `3/3` wins vs. `none`), highest `R@P50` (`0.5371`) and `R@P80` (`0.3615 @ 0.7169`). *(Note higher in-time proximity: DCR `0.5988`, exact match `0.0030`.)* |
| **Standalone synthetic data replacement (TSTR / data sharing demos)** | **`TabDDPM`** | **`0.3905` TSTR PR-AUC (`80.1%` of full-354k TRTR)**, **+59% to +72%** above CTGAN/TVAE; best Corr MAE (`0.0665`), KS (`0.0809`), TVD (`0.0712`), C2ST (`0.9833`); fastest (`66s` fraud / `306s` legit) and smallest VRAM (`26.2 MB`); MIA `0.5041`, exact match `0.0000`. |
| **Not recommended as configured** | `class_weights`, `CTGAN`, `TVAE` | `class_weights` drops PR-AUC (`-0.0216`); `CTGAN` and `TVAE` lag severely on TSTR (`0.2462`, `0.2268`), fidelity, and training speed (`4.6×–6.5×` slower than `TabDDPM`). |

---

## 7. Limitations & Follow-Up Opportunities

1. **Single test period & `n = 3` seeds:** Seed variance does not capture cross-period temporal variance.
2. **TSTR sample-size gap:** Compare `TabDDPM` (`51,751` synthetic rows) against a `50k`-legit + `1,751`-fraud **real subsample TRTR baseline** to isolate synthesis fidelity loss from sample-size loss.
3. **TabDDPM tail inversion fix:** Replacing `QuantileTransformer(output_distribution="normal")` with a slightly tighter clipping range (e.g., `[-3.5, 3.5]`) or Yeo-Johnson / log-shift for heavy-tailed integer columns (`V187`, `V70`, `V91`, `V30`, `C5`) may substantially reduce normalized Wasserstein (`0.1776 → <0.09`).
4. **Un-tuned generators:** V2 used a single reasonable configuration per generator rather than tuning diffusion steps / VAE `loss_factor` / CTGAN `batch_size` on `val`.
5. **Fixed feature schema & no DP:** Results apply to the fixed 50-feature IEEE-CIS schema without formal Differential Privacy (out of scope for V1–V3).

---

## Appendix A: Per-Seed TSTR Results

| Generator | Seed | Legit Fit (s) | Synth Rows | `val` AP | TSTR PR-AUC | TRTR PR-AUC | Ratio | F1 | R@P50 (Test Prec) | R@P80 (Test Prec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctgan` | 42 | 1,449.2 | 51,751 | 0.2790 | 0.2464 | 0.4880 | 0.5049 | 0.3098 | 0.2367 (0.4172) | 0.0869 (0.7527) |
| `ctgan` | 100 | 1,396.2 | 51,751 | 0.2519 | 0.1941 | 0.4804 | 0.4040 | 0.2501 | 0.2367 (0.2672) | 0.0000 (0.0000) |
| `ctgan` | 2024 | 1,383.9 | 51,751 | 0.3537 | 0.2980 | 0.4936 | 0.6037 | 0.3588 | 0.3130 (0.2996) | 0.1727 (0.7557) |
| `tvae` | 42 | 1,943.6 | 51,751 | 0.3153 | 0.2320 | 0.4880 | 0.4753 | 0.3222 | 0.2657 (0.3733) | 0.0955 (0.6760) |
| `tvae` | 100 | 2,003.7 | 51,751 | 0.3265 | 0.2498 | 0.4804 | 0.5201 | 0.3416 | 0.2921 (0.4085) | 0.0800 (0.5742) |
| `tvae` | 2024 | 2,000.6 | 51,751 | 0.2769 | 0.1987 | 0.4936 | 0.4025 | 0.2604 | 0.2229 (0.2592) | 0.0465 (0.4896) |
| `tabddpm` | 42 | 289.5 | 51,751 | 0.4633 | 0.3669 | 0.4880 | 0.7518 | 0.3643 | 0.3947 (0.3250) | 0.2434 (0.7326) |
| `tabddpm` | 100 | 306.0 | 51,751 | 0.4815 | 0.4002 | 0.4804 | 0.8332 | 0.4187 | 0.4102 (0.4145) | 0.2916 (0.7177) |
| `tabddpm` | 2024 | 323.9 | 51,751 | 0.4810 | 0.4043 | 0.4936 | 0.8190 | 0.4305 | 0.4058 (0.4230) | 0.2692 (0.7524) |

## Appendix B: Per-Seed Privacy Results (DCR + Distance-Based MIA)

| Generator | Seed | DCR In-Time Share | DCR Flag (`>0.60`) | DCR Later Share | Exact Match | MIA In-Time AUC | MIA Later AUC |
|---|---:|---:|---|---:|---:|---:|---:|
| `ctgan` | 42 | 0.5127 | `False` | 0.5790 | 0.0000 | 0.5017 | 0.5187 |
| `ctgan` | 100 | 0.5107 | `False` | 0.5967 | 0.0000 | 0.5052 | 0.5134 |
| `ctgan` | 2024 | 0.4863 | `False` | 0.5787 | 0.0000 | 0.5010 | 0.5128 |
| `tvae` | 42 | 0.5005 | `False` | 0.5527 | 0.0000 | 0.5084 | 0.5166 |
| `tvae` | 100 | 0.4853 | `False` | 0.5510 | 0.0000 | 0.4964 | 0.5219 |
| `tvae` | 2024 | 0.4832 | `False` | 0.5483 | 0.0000 | 0.4955 | 0.5122 |
| `tabddpm` | 42 | 0.5260 | `False` | 0.5880 | 0.0000 | 0.5202 | 0.5207 |
| `tabddpm` | 100 | 0.5228 | `False` | 0.6180 | 0.0000 | 0.5026 | 0.5200 |
| `tabddpm` | 2024 | 0.5083 | `False` | 0.5927 | 0.0000 | 0.4894 | 0.5161 |

## Appendix C: Artifact References

* V2 summary & raw tables: `data/synthetic/benchmark_v2/v2_{augmentation,fidelity,privacy,tstr}.{csv,md}` (`v2_augmentation_cells.csv`, `v2_*_results.md`)
* Cached pools, fidelity JSONs, and privacy JSONs: `data/synthetic/benchmark_v2/cache/`
* V1 reference report & baselines: [`reports/v1_research_report.md`](file:///c:/Users/sumit/OneDrive/Desktop/Code_PlayGround/Papers-Implementation/Synfra/reports/v1_research_report.md), `data/synthetic/benchmark_v1/`
* MLflow DB: `mlruns/mlflow.db` (`mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`, experiment `synfra-ieee-cis-v2`)
* Test suite: `tests/` (`32/32` passing)
