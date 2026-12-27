"""Global configuration for the IEEE-CIS synthetic fraud data generator (V1)."""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SYNTHETIC_DIR = DATA_DIR / "synthetic"

TRAIN_TRANSACTION_PATH = RAW_DIR / "train_transaction.csv"
TRAIN_IDENTITY_PATH = RAW_DIR / "train_identity.csv"

SCHEMA_PATH = PROCESSED_DIR / "schema.json"
TRAIN_PARQUET = PROCESSED_DIR / "train.parquet"
VAL_PARQUET = PROCESSED_DIR / "val.parquet"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"

TRAIN_ENCODED_PARQUET = PROCESSED_DIR / "train_encoded.parquet"
VAL_ENCODED_PARQUET = PROCESSED_DIR / "val_encoded.parquet"
TEST_ENCODED_PARQUET = PROCESSED_DIR / "test_encoded.parquet"

# Kaggle competition identifier (only train_*.csv files are used)
KAGGLE_COMPETITION = "ieee-fraud-detection"

# Reproducibility & experiment settings
SEEDS: tuple[int, ...] = (42, 100, 2024)
FEATURE_SELECTION_SEED: int = 42

# Chronological split fractions (oldest -> newest)
SPLIT_FRACTIONS: tuple[float, float, float] = (0.60, 0.20, 0.20)

# Classifier tuning & synthetic augmentation budgets (used in Phases 1.2+)
N_TRIALS: int = 25
AUGMENTATION_RATIOS: tuple[float, ...] = (0.5, 1.0, 2.0)

# CTGAN defaults (sized for 4 GB VRAM RTX 3050 Laptop GPU)
CTGAN_EPOCHS: int = 300
CTGAN_BATCH_SIZE: int = 1000  # Even and divisible by CTGAN_PAC (10); ~1.09s/ep, ~78 MB VRAM
CTGAN_PAC: int = 10
CTGAN_GENERATOR_DIM: tuple[int, ...] = (256, 256)
CTGAN_DISCRIMINATOR_DIM: tuple[int, ...] = (256, 256)
CTGAN_LOG_TRANSFORM_COLS: tuple[str, ...] = ("TransactionAmt",)

# TVAE defaults (V2, Phase 2.1)
TVAE_EPOCHS: int = 300
TVAE_BATCH_SIZE: int = 500
TVAE_EMBEDDING_DIM: int = 128
TVAE_COMPRESS_DIMS: tuple[int, ...] = (128, 128)
TVAE_DECOMPRESS_DIMS: tuple[int, ...] = (128, 128)
TVAE_LOSS_FACTOR: int = 2
TVAE_LOG_TRANSFORM_COLS: tuple[str, ...] = ("TransactionAmt",)

# TabDDPM defaults (V2, Phase 2.1 — compact PyTorch Gaussian + Multinomial diffusion)
TABDDPM_STEPS: int = 500
TABDDPM_EPOCHS: int = 250
TABDDPM_BATCH_SIZE: int = 512
TABDDPM_LR: float = 1e-3
TABDDPM_WEIGHT_DECAY: float = 1e-5
TABDDPM_HIDDEN_DIMS: tuple[int, ...] = (256, 512, 512, 256)
TABDDPM_DROPOUT: float = 0.0
TABDDPM_TIME_DIM: int = 128
TABDDPM_LOG_TRANSFORM_COLS: tuple[str, ...] = ("TransactionAmt",)

# TSTR defaults (V2, Phase 2.3)
TSTR_LEGIT_SUBSAMPLE: int = 50_000

# Experiment tracking (local SQLite MLflow backend; excluded via .gitignore under mlruns/)
MLFLOW_TRACKING_DIR: Path = PROJECT_ROOT / "mlruns"
MLFLOW_TRACKING_URI: str = f"sqlite:///{(MLFLOW_TRACKING_DIR / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT_NAME: str = "synfra-ieee-cis-v1"
BENCHMARK_DIR: Path = SYNTHETIC_DIR / "benchmark_v1"

# V1 Privacy audit (DCR) defaults — Option A: utility uses 100% train fraud;
# dedicated 85/15 split is used for the in-time privacy diagnostic control.
PRIVACY_IN_TIME_HOLDOUT: float = 0.15
DCR_FLAG_THRESHOLD: float = 0.60
DCR_REPEATS: int = 3

# Column roles
ID_COL: str = "TransactionID"
TIME_COL: str = "TransactionDT"
TARGET_COL: str = "isFraud"
PROTECTED_COLS: tuple[str, ...] = (ID_COL, TIME_COL, TARGET_COL)

# High-cardinality identifier columns to frequency-encode on train only
FREQ_ENCODE_COLS: tuple[str, ...] = ("card1", "card2", "addr1")

# Categorical sentinels
MISSING_SENTINEL: str = "__missing__"
UNKNOWN_SENTINEL: str = "__unknown__"

# Feature selection constraints
MISSING_THRESHOLD: float = 0.80
MIN_FEATURES: int = 30
MAX_FEATURES: int = 50
CORR_THRESHOLD: float = 0.95
ADD_MISSING_INDICATORS: bool = False  # If enabled, indicators count strictly toward MAX_FEATURES.

# Starting core feature set (before >80% missingness filter and V* XGBoost gain fill)
CORE_FEATURES: tuple[str, ...] = (
    "TransactionAmt",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card4",
    "card5",
    "card6",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    *(f"C{i}" for i in range(1, 15)),
    *(f"D{i}" for i in range(1, 16)),
)
