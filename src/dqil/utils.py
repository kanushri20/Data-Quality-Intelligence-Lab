"""Shared helpers."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

SENTINELS = {"?", "na", "n/a", "nan", "null", "none", "", "-", "--", "unknown", "missing"}
NUMERIC_SENTINELS = {-999, -9999, 999, 9999, -1}


def split_columns(X: pd.DataFrame):
    """Return (numeric_cols, categorical_cols). Anything non-numeric (or boolean) is categorical."""
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return num, cat


def normalize_text(v) -> str:
    """Canonical form used to detect/repair inconsistent category spellings."""
    s = str(v).strip().casefold()
    s = re.sub(r"[\s_\-\.]+", " ", s)
    return s


def _s(v) -> str:
    """NaN-safe stringify (pandas>=3 string dtype would otherwise propagate NaN through concatenation)."""
    return "<NA>" if pd.isna(v) else str(v)


def row_keys(X: pd.DataFrame, y=None, quantize: float | None = None) -> pd.Series:
    """Hashable per-row key. quantize=None -> exact; quantize=q -> numerics binned to q*std and
    text normalised (near-duplicate key)."""
    num, cat = split_columns(X)
    parts = []
    for c in num:
        col = X[c].astype(float)
        if quantize:
            sd = col.std()
            step = quantize * sd if sd and np.isfinite(sd) else 1.0
            col = (col / step).round()
        parts.append(col.map(_s))
    for c in cat:
        col = X[c].astype(object)
        parts.append(col.map(lambda v: _s(v) if not quantize else (_s(v) if pd.isna(v) else normalize_text(v))))
    if y is not None:
        parts.append(pd.Series([str(v) for v in np.asarray(y)], index=X.index, dtype=object))
    if not parts:
        return pd.Series([""] * len(X), index=X.index)
    key = parts[0].astype(object)
    for p in parts[1:]:
        key = key + "|" + p.astype(object)
    return key
