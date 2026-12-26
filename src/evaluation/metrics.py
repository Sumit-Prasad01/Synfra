"""Val-calibrated thresholds, applied unchanged to test."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve


def f1_threshold(y, s) -> float:
    """Return the threshold maximizing F1 score on (y, s)."""
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f))])


def precision_threshold(y, s, target: float) -> float | None:
    """Threshold with the highest recall among those meeting target precision; None if unreachable."""
    p, r, t = precision_recall_curve(y, s)
    ok = np.where(p[:-1] >= target)[0]
    if len(ok) == 0:
        return None
    best = ok[int(np.argmax(r[:-1][ok]))]
    return float(t[best])


def evaluate(
    y_val,
    s_val,
    y_test,
    s_test,
    targets: tuple[float, ...] = (0.5, 0.8),
) -> dict[str, float | None]:
    """Evaluate predictions on untouched test using thresholds calibrated strictly on val."""
    y_val_arr = np.asarray(y_val)
    s_val_arr = np.asarray(s_val)
    y_test_arr = np.asarray(y_test)
    s_test_arr = np.asarray(s_test)

    val_f1_t = f1_threshold(y_val_arr, s_val_arr)
    out: dict[str, float | None] = {
        "pr_auc": float(average_precision_score(y_test_arr, s_test_arr)),
        "f1": float(f1_score(y_test_arr, s_test_arr >= val_f1_t, zero_division=0)),
        "val_f1_threshold": float(val_f1_t),
    }

    n_pos_test = max(int((y_test_arr == 1).sum()), 1)
    for target in targets:
        k = int(round(target * 100))
        t = precision_threshold(y_val_arr, s_val_arr, target)
        out[f"val_threshold_p{k}"] = None if t is None else float(t)
        if t is None:
            out[f"recall_at_p{k}"] = None
            out[f"test_precision_p{k}"] = None
            continue
        pred = s_test_arr >= t
        n_pred = int(pred.sum())
        tp = int((pred & (y_test_arr == 1)).sum())
        out[f"recall_at_p{k}"] = float(tp / n_pos_test)
        out[f"test_precision_p{k}"] = float(tp / n_pred) if n_pred > 0 else None

    return out
