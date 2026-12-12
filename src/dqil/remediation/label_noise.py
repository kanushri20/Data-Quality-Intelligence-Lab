"""Confidence-based label-issue detection (a compact re-implementation of the confident-learning idea
used by cleanlab). Requires out-of-sample predicted probabilities."""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def find_label_issues(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boolean mask of suspected mislabelled examples.
    Per-class threshold t_k = mean self-confidence of examples labelled k. An example is suspect if it is
    confidently predicted (p_j >= t_j) as a class j != its given label and argmax disagrees."""
    y = np.asarray(y)
    k = proba.shape[1]
    thresholds = np.array([proba[y == c, c].mean() if np.any(y == c) else 1.0 for c in range(k)])
    suspect = np.zeros(len(y), dtype=bool)
    pred = proba.argmax(1)
    for i in range(len(y)):
        cand = [j for j in range(k) if j != y[i] and proba[i, j] >= thresholds[j]]
        if cand and pred[i] != y[i]:
            suspect[i] = True
    return suspect


def out_of_sample_proba(estimator, X, y, cv: int = 5, seed: int = 0) -> np.ndarray:
    counts = np.bincount(np.asarray(y))
    cv = int(max(2, min(cv, counts[counts > 0].min())))
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
    return cross_val_predict(estimator, X, y, cv=skf, method="predict_proba")
