# Model Card & Reproducibility Ledger

| Parameter | Value |
|---|---|
| **Python Version** | 3.12.9 |
| **OS / Platform** | Windows-11-10.0.26300-SP0 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) |
| **PyTorch / CUDA** | 2.16.0+cu132 (cuda=True) |
| **XGBoost** | 3.5.0 |
| **SDV** | 2.2.1 |
| **Dataset** | IEEE-CIS Fraud Detection (train_transaction + train_identity) |
| **Splits (strict < TransactionDT)** | train=354,324 (3.38%) / val=118,108 (3.90%) / test=118,108 (3.44%) |
| **Fixed Schema** | 50 features (45 num, 5 cat) |
| **ID Freq Encoding** | card1, card2, addr1 (train-only normalized, missing as level, unseen=0, integer: false) |
| **Seeds** | [42, 100, 2024] (std ddof=1) |
| **Classifier Tuning** | XGBoost hist GPU, 25 Optuna trials (TPESampler), early stopping=50 on real val aucpr |
| **CTGAN Config** | epochs=300, bs=1000, pac=10, G/D=(256,256), log1p(TransactionAmt) |
| **TVAE Config** | epochs=300, bs=500, emb=128, enc/dec=(128,128), loss_factor=2, log1p(TransactionAmt) |
| **TabDDPM Config** | T=500 cosine, epochs=250, bs=512, lr=1e-3, MLP (256,512,512,256), QuantileTransformer |
| **Privacy Protocol** | Option A: dedicated 85/15 train-period in-time holdout + later-period control |
| **V1 Total XGBoost GPU Time** | 94.2 min (24 cells, 600 fits) |
| **V2 New Aug XGBoost GPU Time** | 74.3 min (18 cells, 450 fits) |
| **V2 TSTR Legit Gen GPU Time** | 184.9 min (9 fits, 50k rows each) |
| **MLflow Store** | sqlite:///mlruns/mlflow.db (synfra-ieee-cis-v1, synfra-ieee-cis-v2) |
