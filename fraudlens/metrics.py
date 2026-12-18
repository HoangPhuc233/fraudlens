"""Evaluation metrics written out explicitly (sklearn is only used for PR-AUC / ROC-AUC)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def confusion(y_true, y_pred) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
    }


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def classification_report(y_true, scores, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    c = confusion(y_true, scores >= threshold)
    precision = _div(c["tp"], c["tp"] + c["fp"])
    recall = _div(c["tp"], c["tp"] + c["fn"])
    has_both = 0 < y_true.sum() < len(y_true)
    return {
        **c,
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * precision * recall, precision + recall),
        "fpr": _div(c["fp"], c["fp"] + c["tn"]),
        "alert_rate": _div(c["tp"] + c["fp"], len(y_true)),
        "pr_auc": float(average_precision_score(y_true, scores)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both else float("nan"),
    }


def best_f1_threshold(y_true, scores) -> float:
    """Pick the threshold with the best F1. Call this on VALIDATION data only."""
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(np.quantile(scores, np.linspace(0.5, 0.999, 300)))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        f1 = classification_report(y_true, scores, t)["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t
