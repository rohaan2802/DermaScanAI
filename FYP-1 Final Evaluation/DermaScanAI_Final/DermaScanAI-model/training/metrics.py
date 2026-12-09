"""Evaluation metrics that put SCC first (FR-10).

Overall accuracy is deliberately not a headline number: with SCC at 8.4% of
PAD-UFES-20, a model that never says SCC still scores over 90% "accuracy" on a
SCC-vs-rest task.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

CANCER = ("BCC", "MEL", "SCC")


def classification_metrics(y_true, y_pred, classes) -> dict:
    """Metrics on argmax predictions. y_true / y_pred are class codes."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scc = y_true == "SCC"
    pred_scc = y_pred == "SCC"
    tp = int(np.sum(scc & pred_scc))
    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro",
                                   zero_division=0)),
        "scc_recall": tp / max(int(scc.sum()), 1),
        "scc_precision": tp / max(int(pred_scc.sum()), 1),
        # The error this project exists to reduce: SCC called actinic keratosis.
        "scc_called_ack": float(np.mean(y_pred[scc] == "ACK")) if scc.any() else 0.0,
        # Any cancer predicted as any cancer class (the referral outcome is the same).
        "cancer_recall": float(np.mean(np.isin(y_pred[np.isin(y_true, CANCER)], CANCER)))
        if np.isin(y_true, CANCER).any() else 0.0,
    }
    tp_f1 = 2 * out["scc_precision"] * out["scc_recall"]
    out["scc_f1"] = tp_f1 / max(out["scc_precision"] + out["scc_recall"], 1e-12)
    return out


def confusion(y_true, y_pred, classes) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=classes)


def threshold_for_recall(is_scc, p_scc, target: float = 0.90) -> float:
    """Highest P(SCC) threshold whose SCC recall is still >= target.

    Highest, because each step down raises recall but also raises false
    alarms. Chosen on out-of-fold predictions, never on the test set.
    """
    is_scc = np.asarray(is_scc, bool)
    p = np.asarray(p_scc, float)
    if not is_scc.any():
        raise ValueError("No SCC samples to tune on")
    best = float(np.min(p[is_scc]))                     # recall 1.0 fallback
    for t in np.unique(p[is_scc])[::-1]:
        if np.mean(p[is_scc] >= t) >= target:
            best = float(t)
            break
    return float(np.clip(best, 1e-4, 0.9999))


def alert_metrics(is_scc, p_scc, threshold: float) -> dict:
    is_scc = np.asarray(is_scc, bool)
    alert = np.asarray(p_scc) >= threshold
    tp = int(np.sum(alert & is_scc))
    return {"scc_alert_recall": tp / max(int(is_scc.sum()), 1),
            "scc_alert_precision": tp / max(int(alert.sum()), 1),
            "alert_rate": float(alert.mean())}


def wilson_interval(k: int, n: int, z: float = 1.96):
    """95% confidence interval for a proportion k/n (Wilson score)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_std(rows: list, key: str):
    vals = np.array([r[key] for r in rows], float)
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
