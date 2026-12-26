"""V1 privacy/memorization audit: Gower-style Distance to Closest Record (DCR).

Note: DCR only measures empirical memorization risk against this specific nearest-neighbor
distance test. Never describe outputs as "safe", "anonymous", "DPDP compliant", or
"GDPR compliant".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import DCR_FLAG_THRESHOLD, DCR_REPEATS, PRIVACY_IN_TIME_HOLDOUT

DCR_DISCLAIMER = (
    "DCR measures empirical memorization risk against this specific nearest-neighbor test only. "
    "It is not a mathematical guarantee of privacy or regulatory compliance."
)


def split_in_time_control(
    fraud_df: pd.DataFrame,
    holdout_frac: float = PRIVACY_IN_TIME_HOLDOUT,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out a seeded fraction of train-period fraud as an in-time privacy control.

    Used strictly for diagnostic privacy audits (Option A: benchmark utility generators
    continue to train on 100% of train fraud).
    """
    if not (0.0 < holdout_frac < 1.0):
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}.")
    n = len(fraud_df)
    n_holdout = int(round(n * holdout_frac))
    if n_holdout < 1 or n - n_holdout < 1:
        raise ValueError(f"Cannot split {n} fraud rows with holdout_frac={holdout_frac}.")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    ctrl_idx = np.sort(perm[:n_holdout])
    mem_idx = np.sort(perm[n_holdout:])
    return (
        fraud_df.iloc[mem_idx].reset_index(drop=True),
        fraud_df.iloc[ctrl_idx].reset_index(drop=True),
    )


def _encode(
    frames: list[pd.DataFrame],
    members: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Scale numerics using members' 1st-99th percentile range and code categoricals symmetrically."""
    if numeric_cols:
        lo = members[numeric_cols].quantile(0.01)
        hi = members[numeric_cols].quantile(0.99)
        scale = (hi - lo).replace(0, 1).fillna(1)
    else:
        lo = scale = None

    if categorical_cols:
        cats_union = pd.concat([f[categorical_cols] for f in frames], ignore_index=True).astype(str)
        codes = {c: pd.Index(cats_union[c].unique()) for c in categorical_cols}
    else:
        codes = {}

    out: list[tuple[np.ndarray, np.ndarray]] = []
    for f in frames:
        if numeric_cols:
            num_arr = ((f[numeric_cols] - lo) / scale).clip(-1, 2).fillna(-2).to_numpy("float32")
        else:
            num_arr = np.empty((len(f), 0), dtype="float32")
        cat_arr = np.zeros((len(f), len(categorical_cols)), dtype="int32")
        for j, c in enumerate(categorical_cols):
            cat_arr[:, j] = codes[c].get_indexer(f[c].astype(str))
        out.append((num_arr, cat_arr))
    return out


def _nearest(
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    chunk: int = 64,
) -> np.ndarray:
    """Compute Gower-style distance from each row in ``a`` to its nearest neighbor in ``b``."""
    (an, ac), (bn, bc) = a, b
    n_a = len(an)
    d = np.empty(n_a, dtype="float32")
    width = max(an.shape[1] + ac.shape[1], 1)

    for i in range(0, n_a, chunk):
        end = i + chunk
        dist_sum = np.zeros((min(chunk, n_a - i), len(bn)), dtype="float32")
        if an.shape[1] > 0:
            dist_sum += np.minimum(np.abs(an[i:end, None, :] - bn[None, :, :]), 1.0).sum(axis=2)
        if ac.shape[1] > 0:
            dist_sum += (ac[i:end, None, :] != bc[None, :, :]).sum(axis=2)
        d[i:end] = dist_sum.min(axis=1) / width
    return d


def dcr_report(
    synth: pd.DataFrame,
    members: pd.DataFrame,
    control: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int = 42,
    repeats: int = DCR_REPEATS,
    flag_threshold: float = DCR_FLAG_THRESHOLD,
    chunk: int = 64,
) -> dict[str, Any]:
    """Compare synthetic DCR against equal-sized ``members`` and ``control`` reference sets.

    Args:
        synth: Synthetic fraud feature rows.
        members: Real fraud rows the generator was trained on.
        control: Held-out real fraud rows the generator never saw (in-time or later-period).
        numeric_cols: Numeric feature column names.
        categorical_cols: Categorical feature column names.
        seed: Random seed controlling equal-size subsampling.
        repeats: Number of equal-size subsampling repeats to average over.
        flag_threshold: Heuristic threshold on ``share_closer_to_members`` (default 0.60).
        chunk: Batch size of synthetic rows per vectorized distance block.
    """
    if len(synth) == 0 or len(members) == 0 or len(control) == 0:
        raise ValueError("synth, members, and control must all be non-empty.")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")

    num = list(numeric_cols)
    cat = list(categorical_cols)
    s, m, c = _encode([synth, members, control], members, num, cat)
    n_ref = min(len(members), len(control))

    rng = np.random.default_rng(int(seed))
    rows: list[dict[str, float]] = []
    for _ in range(repeats):
        mi = rng.choice(len(members), n_ref, replace=False)
        ci = rng.choice(len(control), n_ref, replace=False)
        dm = _nearest(s, (m[0][mi], m[1][mi]), chunk=chunk)
        dc = _nearest(s, (c[0][ci], c[1][ci]), chunk=chunk)
        rows.append(
            {
                "median_members": float(np.median(dm)),
                "median_control": float(np.median(dc)),
                "p5_members": float(np.percentile(dm, 5)),
                "p5_control": float(np.percentile(dc, 5)),
                "share_closer_to_members": float(np.mean(dm < dc) + 0.5 * np.mean(dm == dc)),
            }
        )

    out: dict[str, Any] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["exact_match_rate"] = float(np.mean(_nearest(s, m, chunk=chunk) == 0.0))
    out["reference_size"] = int(n_ref)
    out["n_synth"] = int(len(synth))
    out["repeats"] = int(repeats)
    out["flag_threshold"] = float(flag_threshold)
    out["memorization_flag"] = bool(out["share_closer_to_members"] > flag_threshold)
    return out


def dual_control_dcr_report(
    synth: pd.DataFrame,
    members: pd.DataFrame,
    in_time_control: pd.DataFrame,
    later_control: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    seed: int = 42,
    repeats: int = DCR_REPEATS,
    flag_threshold: float = DCR_FLAG_THRESHOLD,
    chunk: int = 64,
) -> dict[str, Any]:
    """Run DCR against both the in-time train-period holdout and later-period val/test fraud.

    Memorization flag is evaluated against the **in-time** control to separate memorization
    from temporal drift.
    """
    in_time = dcr_report(
        synth=synth,
        members=members,
        control=in_time_control,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        seed=seed,
        repeats=repeats,
        flag_threshold=flag_threshold,
        chunk=chunk,
    )
    later = dcr_report(
        synth=synth,
        members=members,
        control=later_control,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        seed=seed,
        repeats=repeats,
        flag_threshold=flag_threshold,
        chunk=chunk,
    )
    return {
        "in_time_control": in_time,
        "later_period_control": later,
        "memorization_flag": bool(in_time["memorization_flag"]),
        "disclaimer": DCR_DISCLAIMER,
    }
