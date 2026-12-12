from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, brier_score_loss)


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    conf, pred = proba.max(1), proba.argmax(1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(y_true, proba) -> dict:
    y_true = np.asarray(y_true)
    pred = proba.argmax(1)
    k = proba.shape[1]
    avg = "binary" if k == 2 else "macro"
    out = {"accuracy": accuracy_score(y_true, pred), "balanced_accuracy": balanced_accuracy_score(y_true, pred),
           "precision": precision_score(y_true, pred, average=avg, zero_division=0),
           "recall": recall_score(y_true, pred, average=avg, zero_division=0),
           "f1": f1_score(y_true, pred, average=avg, zero_division=0), "ece": expected_calibration_error(y_true, proba)}
    try:
        if k == 2:
            out["roc_auc"] = roc_auc_score(y_true, proba[:, 1]); out["pr_auc"] = average_precision_score(y_true, proba[:, 1])
            out["brier"] = brier_score_loss(y_true, proba[:, 1])
        else:
            out["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr"); out["pr_auc"] = np.nan; out["brier"] = np.nan
    except ValueError:
        out["roc_auc"] = out["pr_auc"] = out["brier"] = np.nan
    return {k_: float(v) for k_, v in out.items()}
