"""Data loading, memory downcasting, chronological splitting, and test fixture for IEEE-CIS."""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

from src.config import (
    ID_COL,
    SPLIT_FRACTIONS,
    TARGET_COL,
    TIME_COL,
    TRAIN_IDENTITY_PATH,
    TRAIN_TRANSACTION_PATH,
    PROTECTED_COLS,
)

_FLOAT32_MAX = float(np.finfo(np.float32).max)

# Known IEEE-CIS categorical / string columns (avoids mis-typing sparse cols like R_emaildomain).
_IEEE_CIS_STRING_COLS: frozenset[str] = frozenset(
    {
        "ProductCD",
        "card4",
        "card6",
        "P_emaildomain",
        "R_emaildomain",
        *(f"M{i}" for i in range(1, 10)),
        "DeviceType",
        "DeviceInfo",
        "id_12",
        "id_15",
        "id_16",
        "id_23",
        "id_27",
        "id_28",
        "id_29",
        "id_30",
        "id_31",
        "id_33",
        "id_34",
        "id_35",
        "id_36",
        "id_37",
        "id_38",
    }
)
_NUMERIC_NAME_RE = re.compile(r"^(TransactionAmt|card[1235]|addr[12]|dist[12]|C\d+|D\d+|V\d+|id_(0[1-9]|1[0134789]|2[012456]|32))$")


def _build_ieee_cis_arrow_types(csv_path: Path) -> dict[str, pa.DataType]:
    """Build explicit PyArrow column types from CSV header to prevent float64 OOM spikes."""
    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    type_map: dict[str, pa.DataType] = {}
    for col in cols:
        if col in (ID_COL, TIME_COL):
            type_map[col] = pa.int64()
        elif col == TARGET_COL:
            type_map[col] = pa.int8()
        elif col in _IEEE_CIS_STRING_COLS:
            type_map[col] = pa.string()
        elif _NUMERIC_NAME_RE.match(col):
            type_map[col] = pa.float32()
    return type_map


def _read_csv_low_memory(csv_path: Path, downcast: bool = True) -> pd.DataFrame:
    """Read CSV with PyArrow streaming reader and float32 numerics for low peak RAM."""
    if not downcast:
        return pd.read_csv(csv_path)

    arrow_types = _build_ieee_cis_arrow_types(csv_path)
    convert_options = pv.ConvertOptions(
        column_types=arrow_types,
        strings_can_be_null=True,
        null_values=["", "NA", "NaN", "nan", "null", "NULL"],
    )
    read_options = pv.ReadOptions(block_size=16 * 1024 * 1024)
    table = pv.read_csv(str(csv_path), read_options=read_options, convert_options=convert_options)
    df = table.to_pandas(self_destruct=True, split_blocks=True)
    del table
    gc.collect()
    return downcast_numeric(df, exclude_cols=PROTECTED_COLS, copy=False)


def downcast_numeric(
    df: pd.DataFrame,
    exclude_cols: Iterable[str] = PROTECTED_COLS,
    copy: bool = True,
) -> pd.DataFrame:
    """Downcast numeric columns to reduce memory while leaving protected columns untouched.

    Never converts ``TransactionID``, ``TransactionDT``, or ``isFraud`` to floats.
    """
    excluded = set(exclude_cols)
    out = df.copy() if copy else df
    for col in out.columns:
        if col in excluded:
            continue
        series = out[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        if pd.api.types.is_float_dtype(series):
            if series.dtype == np.float32:
                continue
            finite = series.dropna()
            if finite.empty:
                out[col] = series.astype("float32")
            else:
                abs_max = float(np.abs(finite.to_numpy(dtype="float64")).max())
                if np.isfinite(abs_max) and abs_max <= _FLOAT32_MAX:
                    out[col] = series.astype("float32")
        elif pd.api.types.is_integer_dtype(series):
            out[col] = pd.to_numeric(series, downcast="integer")
    return out


def _reject_kaggle_test_file(path: Path) -> None:
    if path.name.lower().startswith("test_"):
        raise ValueError(
            f"Refusing to load Kaggle test file '{path.name}': only labeled train_*.csv files are allowed."
        )


def load_ieee_cis(
    transaction_path: str | Path = TRAIN_TRANSACTION_PATH,
    identity_path: str | Path = TRAIN_IDENTITY_PATH,
    downcast: bool = True,
) -> pd.DataFrame:
    """Load IEEE-CIS train tables, downcast non-protected numerics, and left-join identity.

    Reads numeric IEEE-CIS columns directly as ``float32`` (while keeping ``TransactionID``,
    ``TransactionDT``, and ``isFraud`` as integers) to avoid large ``float64`` allocation spikes.

    Raises:
        FileNotFoundError: If either CSV is missing.
        ValueError: If a test_*.csv file is passed, IDs are duplicated, row count changes,
            or TransactionID / TransactionDT are not integer dtypes.
    """
    tx_path = Path(transaction_path)
    id_path = Path(identity_path)
    _reject_kaggle_test_file(tx_path)
    _reject_kaggle_test_file(id_path)

    if not tx_path.exists():
        raise FileNotFoundError(
            f"Missing '{tx_path}'. Run `python scripts/download_and_prepare.py` or place IEEE-CIS train CSVs in data/raw/."
        )
    if not id_path.exists():
        raise FileNotFoundError(
            f"Missing '{id_path}'. Run `python scripts/download_and_prepare.py` or place IEEE-CIS train CSVs in data/raw/."
        )

    tx = _read_csv_low_memory(tx_path, downcast=downcast)
    ident = _read_csv_low_memory(id_path, downcast=downcast)

    if tx[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} values found in '{tx_path.name}'.")
    if ident[ID_COL].duplicated().any():
        raise ValueError(f"Duplicate {ID_COL} values found in '{id_path.name}'.")

    tx_rows = len(tx)
    merged = tx.merge(ident, on=ID_COL, how="left", validate="one_to_one", copy=False)
    del tx, ident
    gc.collect()

    if len(merged) != tx_rows:
        raise ValueError(
            f"Left-join changed row count: expected {tx_rows}, got {len(merged)}."
        )

    for col in (ID_COL, TIME_COL, TARGET_COL):
        if col not in merged.columns:
            raise ValueError(f"Required column '{col}' is missing after loading IEEE-CIS.")
    for col in (ID_COL, TIME_COL):
        if not pd.api.types.is_integer_dtype(merged[col]):
            raise ValueError(
                f"Expected integer dtype for '{col}', got {merged[col].dtype}."
            )

    return merged


def chronological_split(
    df: pd.DataFrame,
    fractions: tuple[float, float, float] = SPLIT_FRACTIONS,
    time_col: str = TIME_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by timestamp value with strict ``<`` boundaries.

    Rows sharing a boundary timestamp are assigned to the **later** split so that
    equal timestamps never straddle a split boundary:
        - ``train``: ``TransactionDT < val_start_dt``
        - ``val``:   ``val_start_dt <= TransactionDT < test_start_dt``
        - ``test``:  ``TransactionDT >= test_start_dt``

    Actual split proportions may differ slightly from ``fractions`` due to boundary ties.
    """
    if len(fractions) != 3 or any(f <= 0 for f in fractions):
        raise ValueError(f"fractions must be three positive floats, got {fractions}.")
    if not np.isclose(sum(fractions), 1.0, atol=1e-6):
        raise ValueError(f"fractions must sum to 1.0, got {sum(fractions)}.")
    if time_col not in df.columns:
        raise ValueError(f"Missing time column '{time_col}'.")
    if df[time_col].isna().any():
        raise ValueError(f"Time column '{time_col}' contains missing values.")

    n = len(df)
    if n < 3:
        raise ValueError(f"Need at least 3 rows to split chronologically, got {n}.")

    # Determine timestamp boundaries using only lightweight index columns (avoids copying full df).
    sort_cols = [time_col, ID_COL] if ID_COL in df.columns else [time_col]
    key_sorted = df[sort_cols].sort_values(sort_cols, kind="mergesort")
    val_idx = int(n * fractions[0])
    test_idx = int(n * (fractions[0] + fractions[1]))

    val_start_dt = key_sorted[time_col].iloc[val_idx]
    test_start_dt = key_sorted[time_col].iloc[test_idx]

    train_idx = key_sorted.index[key_sorted[time_col] < val_start_dt]
    val_split_idx = key_sorted.index[
        (key_sorted[time_col] >= val_start_dt) & (key_sorted[time_col] < test_start_dt)
    ]
    test_split_idx = key_sorted.index[key_sorted[time_col] >= test_start_dt]
    del key_sorted

    train = df.loc[train_idx].reset_index(drop=True)
    val = df.loc[val_split_idx].reset_index(drop=True)
    test = df.loc[test_split_idx].reset_index(drop=True)

    for name, part in (("train", train), ("val", val), ("test", test)):
        if part.empty:
            raise ValueError(
                f"Chronological split produced an empty '{name}' split "
                f"(val_start_dt={val_start_dt}, test_start_dt={test_start_dt})."
            )

    if not (train[time_col].max() < val[time_col].min()):
        raise ValueError("train overlaps val in time after split.")
    if not (val[time_col].max() < test[time_col].min()):
        raise ValueError("val overlaps test in time after split.")
    if len(train) + len(val) + len(test) != n:
        raise ValueError("Row count not conserved across chronological splits.")

    return train, val, test


def split_summary(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    time_col: str = TIME_COL,
    target_col: str = TARGET_COL,
) -> dict[str, dict[str, float | int]]:
    """Return row count, actual fraction, fraud count, fraud rate, and time range per split."""
    total = len(train) + len(val) + len(test)
    summary: dict[str, dict[str, float | int]] = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        fraud_count = int(part[target_col].sum())
        summary[name] = {
            "rows": int(len(part)),
            "fraction": float(len(part) / total),
            "fraud_count": fraud_count,
            "fraud_rate": float(part[target_col].mean()),
            "min_dt": int(part[time_col].min()),
            "max_dt": int(part[time_col].max()),
        }
    return summary


def _make_base_fixture(n: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate paired synthetic transaction and identity tables mimicking IEEE-CIS."""
    rng = np.random.default_rng(seed)

    tx_id = np.arange(2987000, 2987000 + n, dtype="int64")

    # Strictly ascending base timestamps with deliberate ties at split boundaries.
    dt = np.arange(86400, 86400 + n * 100, 100, dtype="int64")
    if n >= 20:
        b1 = int(n * SPLIT_FRACTIONS[0])
        b2 = int(n * (SPLIT_FRACTIONS[0] + SPLIT_FRACTIONS[1]))
        # Create clusters of identical timestamps straddling the positional boundaries.
        dt[b1 - 2 : b1 + 3] = dt[b1]
        dt[b2 - 2 : b2 + 3] = dt[b2]

    # Signal-driven ~3.5% fraud labels.
    latent = rng.normal(0.0, 1.0, size=n)
    probs = 1.0 / (1.0 + np.exp(-(latent - 3.6)))
    y = rng.binomial(1, probs).astype("int8")
    # Guarantee both classes exist even for small n.
    if y.sum() < 5 and n >= 100:
        top_idx = np.argsort(latent)[-max(5, int(round(n * 0.035))):]
        y[:] = 0
        y[top_idx] = 1

    # Core transaction columns.
    tx_amt = np.exp(rng.normal(4.3 + 0.5 * y, 0.9, size=n)).round(2)
    product_cd = rng.choice(["W", "C", "R", "H", "S"], size=n, p=[0.65, 0.12, 0.08, 0.08, 0.07])

    # High-cardinality ID columns (with missingness and unseen values in val/test).
    train_cutoff = int(n * SPLIT_FRACTIONS[0])
    card1 = rng.integers(1000, 1120, size=n).astype("float64")
    card2 = rng.integers(100, 190, size=n).astype("float64")
    addr1 = rng.integers(100, 160, size=n).astype("float64")
    card1[rng.random(n) < 0.05] = np.nan
    card2[rng.random(n) < 0.08] = np.nan
    addr1[rng.random(n) < 0.12] = np.nan
    if n > train_cutoff + 10:
        card1[train_cutoff + 2] = 99999.0
        card2[train_cutoff + 3] = 88888.0
        addr1[train_cutoff + 4] = 77777.0

    card3 = rng.choice([150.0, 185.0, 100.0, 144.0], size=n, p=[0.80, 0.12, 0.05, 0.03])
    card4_vals = np.array(
        rng.choice(["visa", "mastercard", "discover", "american express"], size=n, p=[0.60, 0.30, 0.05, 0.05]),
        dtype="object",
    )
    card4_vals[rng.random(n) < 0.03] = np.nan
    if n > train_cutoff + 10:
        card4_vals[train_cutoff + 5] = "unseen_network"

    card5 = rng.choice([226.0, 224.0, 166.0, 102.0], size=n, p=[0.50, 0.25, 0.15, 0.10]).astype("float64")
    card5[rng.random(n) < 0.02] = np.nan

    card6_vals = np.array(
        rng.choice(["debit", "credit"], size=n, p=[0.70, 0.30]),
        dtype="object",
    )
    card6_vals[rng.random(n) < 0.03] = np.nan

    p_email = np.array(
        rng.choice(["gmail.com", "yahoo.com", "hotmail.com", "aol.com"], size=n, p=[0.45, 0.25, 0.20, 0.10]),
        dtype="object",
    )
    p_email[rng.random(n) < 0.15] = np.nan
    r_email = np.array(
        rng.choice(["gmail.com", "yahoo.com", "icloud.com"], size=n, p=[0.50, 0.30, 0.20]),
        dtype="object",
    )
    r_email[rng.random(n) < 0.55] = np.nan
    if n > train_cutoff + 15:
        p_email[train_cutoff + 6] = "newdomain.example"

    data: dict[str, np.ndarray] = {
        ID_COL: tx_id,
        TIME_COL: dt,
        TARGET_COL: y,
        "TransactionAmt": tx_amt,
        "ProductCD": product_cd,
        "card1": card1,
        "card2": card2,
        "card3": card3,
        "card4": card4_vals,
        "card5": card5,
        "card6": card6_vals,
        "addr1": addr1,
        "P_emaildomain": p_email,
        "R_emaildomain": r_email,
    }

    # Count features C1..C14 (integers).
    for i in range(1, 15):
        data[f"C{i}"] = rng.poisson(lam=1.0 + 0.3 * i * 0.2 + 0.6 * y, size=n).astype("float64")

    # Delta features D1..D15 (D14, D15 deliberately >85% missing so they get dropped).
    for i in range(1, 16):
        vals = np.abs(rng.normal(20.0 * i, 10.0 * i, size=n)).round(1)
        miss_rate = 0.88 if i >= 14 else min(0.60, 0.05 + 0.03 * i)
        vals[rng.random(n) < miss_rate] = np.nan
        data[f"D{i}"] = vals

    # V1..V25: signal columns, near-duplicate pairs (|corr| > 0.99), constant, and >85% missing.
    v1 = latent * 1.5 + 0.8 * y + rng.normal(0.0, 0.3, size=n)
    data["V1"] = v1
    data["V2"] = v1 * 1.02 + rng.normal(0.0, 0.01, size=n)  # near-duplicate of V1
    for i in range(3, 23):
        weight = max(0.05, (23 - i) * 0.06)
        col_vals = weight * latent + 0.5 * weight * y + rng.normal(0.0, 1.0, size=n)
        col_vals[rng.random(n) < 0.10] = np.nan
        data[f"V{i}"] = col_vals
    data["V23"] = np.full(n, 1.0, dtype="float64")  # constant column (should be dropped)
    for i in (24, 25):
        sparse = rng.normal(0.0, 1.0, size=n)
        sparse[rng.random(n) < 0.90] = np.nan  # >80% missing (should be dropped)
        data[f"V{i}"] = sparse

    tx_df = pd.DataFrame(data)

    # Subset of rows has identity records (mimics real IEEE-CIS partial coverage).
    id_mask = rng.random(n) < 0.35
    id_tx_ids = tx_id[id_mask]
    m = len(id_tx_ids)
    id_01 = rng.normal(-10.0, 15.0, size=m)
    id_02 = rng.normal(100000.0, 40000.0, size=m)
    id_02[rng.random(m) < 0.85] = np.nan
    device_type = rng.choice(["desktop", "mobile"], size=m, p=[0.6, 0.4])
    id_df = pd.DataFrame(
        {
            ID_COL: id_tx_ids,
            "id_01": id_01,
            "id_02": id_02,
            "DeviceType": device_type,
        }
    )

    return tx_df, id_df


def make_fixture_raw_pair(n: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return synthetic ``(train_transaction, train_identity)`` DataFrames for join testing."""
    return _make_base_fixture(n=n, seed=seed)


def make_fixture(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Create a lightweight synthetic IEEE-CIS-like merged DataFrame for pytest (~3.5% fraud)."""
    tx_df, id_df = _make_base_fixture(n=n, seed=seed)
    merged = tx_df.merge(id_df, on=ID_COL, how="left", validate="one_to_one")
    return downcast_numeric(merged, exclude_cols=PROTECTED_COLS)
