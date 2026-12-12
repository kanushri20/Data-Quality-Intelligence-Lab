"""Controlled data-corruption simulator.

Every function is pure (returns copies) and driven by an explicit RNG, so every corrupted dataset is exactly
reproducible from (spec, seed). A CorruptionLog records what was changed so ground truth is always known.

Spec format (dict):  {"type": "missing", "rate": 0.1, "mechanism": "MCAR"|"MAR", "columns": [...]}
                     {"type": "label_noise", "rate": 0.1, "mode": "symmetric"|"asymmetric"}
                     {"type": "duplicates", "rate": 0.15}
                     {"type": "outliers", "rate": 0.02, "magnitude": 8}
                     {"type": "category_noise", "rate": 0.2}
                     {"type": "leakage", "strength": 0.97}
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from ..utils import split_columns

LEAK_COL = "leak_feature"


@dataclass
class CorruptionLog:
    events: list = field(default_factory=list)

    def add(self, **kw): self.events.append(kw)


def scenario_name(specs: list[dict]) -> str:
    if not specs:
        return "clean"
    parts = []
    for s in specs:
        lvl = s.get("rate", s.get("strength", ""))
        parts.append(f"{s['type']}_{lvl:g}" if isinstance(lvl, (int, float)) else s["type"])
    return "+".join(parts)


def inject_missing(X, rate, rng, columns=None, mechanism="MCAR", log=None):
    X = X.copy()
    cols = list(columns) if columns else list(X.columns)
    if mechanism.upper() == "MCAR":
        for c in cols:
            mask = rng.random(len(X)) < rate
            X[c] = X[c].astype(object).where(~mask, np.nan) if not pd.api.types.is_numeric_dtype(X[c]) else X[c].astype(float).where(~mask, np.nan)
    elif mechanism.upper() == "MAR":
        # Missingness probability depends on an *observed* driver column (the first numeric column not being masked
        # when possible), rescaled so the expected overall rate equals `rate`.
        num, _ = split_columns(X)
        driver = next((c for c in num if c not in cols), num[0] if num else None)
        if driver is None:
            return inject_missing(X, rate, rng, columns, "MCAR", log)
        ranks = X[driver].rank(pct=True).fillna(0.5).to_numpy()
        w = ranks / ranks.mean()
        prob = np.clip(rate * w, 0, 0.95)
        for c in cols:
            mask = rng.random(len(X)) < prob
            X[c] = X[c].astype(float).where(~mask, np.nan) if pd.api.types.is_numeric_dtype(X[c]) else X[c].astype(object).where(~mask, np.nan)
    else:
        raise ValueError(mechanism)
    if log: log.add(type="missing", rate=rate, mechanism=mechanism, realised=float(X[cols].isna().to_numpy().mean()))
    return X


def flip_labels(y, rate, rng, mode="symmetric", log=None):
    y = np.asarray(y).copy()
    classes = np.unique(y)
    idx = rng.choice(len(y), int(round(rate * len(y))), replace=False)
    for i in idx:
        others = classes[classes != y[i]]
        if mode == "asymmetric":
            y[i] = others[np.argmin(np.abs(others - y[i]))] if len(others) else y[i]
        else:
            y[i] = rng.choice(others)
    if log: log.add(type="label_noise", rate=rate, mode=mode, n_flipped=int(len(idx)))
    return y, idx


def add_duplicates(X, y, rate, rng, log=None):
    n_new = int(round(rate * len(X)))
    src = rng.choice(len(X), n_new, replace=True)
    Xn = pd.concat([X, X.iloc[src]], ignore_index=True)
    yn = np.concatenate([np.asarray(y), np.asarray(y)[src]])
    if log: log.add(type="duplicates", rate=rate, n_added=n_new)
    return Xn, yn


def inject_outliers(X, rate, rng, magnitude=8.0, log=None):
    X = X.copy()
    num, _ = split_columns(X)
    total = 0
    for c in num:
        v = X[c].astype(float)
        mask = rng.random(len(X)) < rate
        sd, mu = v.std(), v.mean()
        sign = rng.choice([-1.0, 1.0], len(X))
        X[c] = v.where(~mask, mu + sign * magnitude * (sd if np.isfinite(sd) and sd > 0 else 1.0))
        total += int(mask.sum())
    if log: log.add(type="outliers", rate=rate, magnitude=magnitude, n_cells=total)
    return X


_VARIANTS = [str.upper, str.lower, lambda s: " " + s, lambda s: s + " ", lambda s: s.title(), lambda s: s.replace(" ", "_")]


def inject_category_noise(X, rate, rng, log=None):
    X = X.copy()
    _, cat = split_columns(X)
    n_changed = 0
    for c in cat:
        col = X[c].astype(object).copy()
        for i in np.where((rng.random(len(X)) < rate) & col.notna().to_numpy())[0]:
            f = _VARIANTS[rng.integers(len(_VARIANTS))]
            col.iloc[i] = f(str(col.iloc[i])); n_changed += 1
        X[c] = col
    if log: log.add(type="category_noise", rate=rate, n_changed=n_changed)
    return X


def add_leakage(X, y, strength, rng, log=None):
    """Add a feature that agrees with the label with probability `strength` (post-hoc/leaky proxy)."""
    X = X.copy()
    y = np.asarray(y)
    classes = np.unique(y)
    leak = y.astype(float).copy()
    wrong = rng.random(len(y)) > strength
    leak[wrong] = rng.choice(classes, wrong.sum())
    X[LEAK_COL] = leak + rng.normal(0, 0.05, len(y))
    if log: log.add(type="leakage", strength=strength)
    return X


def decoy_leak_column(X_test, X_train_leak: pd.Series, rng):
    """At deployment the leaky proxy is NOT informative: fill it with draws from its training marginal."""
    X_test = X_test.copy()
    X_test[LEAK_COL] = rng.choice(X_train_leak.to_numpy(), len(X_test))
    return X_test


def apply_corruptions(X, y, specs: list[dict], seed: int):
    """Apply a list of corruption specs. Order: leakage -> category noise -> missing -> outliers -> label noise -> duplicates.
    Returns (X_corrupted, y_corrupted, log, info) where info maps to ground-truth positions."""
    rng = np.random.default_rng(seed)
    log = CorruptionLog()
    Xc, yc = X.copy(), np.asarray(y).copy()
    order = ["leakage", "category_noise", "missing", "outliers", "label_noise", "duplicates"]
    info = {"flipped_idx": np.array([], dtype=int), "has_leak": False}
    for t in order:
        for s in [s for s in specs if s["type"] == t]:
            if t == "leakage":
                Xc = add_leakage(Xc, yc, s.get("strength", 0.97), rng, log); info["has_leak"] = True
            elif t == "category_noise":
                Xc = inject_category_noise(Xc, s["rate"], rng, log)
            elif t == "missing":
                Xc = inject_missing(Xc, s["rate"], rng, s.get("columns"), s.get("mechanism", "MCAR"), log)
            elif t == "outliers":
                Xc = inject_outliers(Xc, s["rate"], rng, s.get("magnitude", 8.0), log)
            elif t == "label_noise":
                yc, idx = flip_labels(yc, s["rate"], rng, s.get("mode", "symmetric"), log); info["flipped_idx"] = idx
            elif t == "duplicates":
                Xc, yc = add_duplicates(Xc, yc, s["rate"], rng, log)
    return Xc, yc, log, info
