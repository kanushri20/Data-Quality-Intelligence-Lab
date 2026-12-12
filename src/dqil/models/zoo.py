"""Five model families, identical hyper-parameters across all experiments (no per-scenario tuning, by design)."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

MODEL_NAMES = ["logreg", "tree", "rf", "xgb", "mlp"]
MODEL_LABELS = {"logreg": "Logistic Regression", "tree": "Decision Tree", "rf": "Random Forest",
                "xgb": "XGBoost", "mlp": "MLP"}


def build_model(name: str, seed: int, y_train: np.ndarray, class_weight: bool = False):
    cw = "balanced" if class_weight else None
    n_classes = len(np.unique(y_train))
    if name == "logreg":
        return LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)
    if name == "tree":
        return DecisionTreeClassifier(min_samples_leaf=5, class_weight=cw, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight=cw, n_jobs=1, random_state=seed)
    if name == "xgb":
        kw = {}
        if class_weight and n_classes == 2:
            pos = max(int((y_train == 1).sum()), 1); kw["scale_pos_weight"] = float((y_train == 0).sum() / pos)
        return XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.1, subsample=0.9, tree_method="hist",
                             n_jobs=1, random_state=seed, verbosity=0, eval_metric="logloss", **kw)
    if name == "mlp":   # sklearn MLP has no class_weight; documented limitation
        return MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=seed)
    raise ValueError(name)
