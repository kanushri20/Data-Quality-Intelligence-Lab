"""Input validation: catch bad uploads and unusable datasets *before* they reach profiling or the models.

Everything here is UI-agnostic (no Streamlit import) so it can be unit-tested and reused from scripts.
Functions return a `Validation` object with human-readable `errors` (blocking) and `warnings` (informational).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".xls")
MAX_UPLOAD_MB = 200
MIN_ROWS = 30            # below this, train/test splits and statistics are not meaningful
WARN_ROWS = 100_000      # above this, profiling and experiments get slow; warn, do not block
MAX_CLASSES = 20         # more distinct target values than this usually means regression or an ID column


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def check_upload(filename: str, size_bytes: int, max_mb: float = MAX_UPLOAD_MB) -> Validation:
    """Checks that can run before the file is read: type, emptiness and size."""
    v = Validation()
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        shown = ext or "this file type"
        v.errors.append(f"{shown} is not supported. Please upload a CSV, TSV or Excel file.")
    if size_bytes == 0:
        v.errors.append("The file is empty.")
    elif size_bytes > max_mb * 1024 * 1024:
        v.errors.append(f"The file is {size_bytes / 1e6:.1f} MB, above the {max_mb} MB limit. "
                        "Try a smaller sample of your rows.")
    return v


def read_table(source, filename: str) -> pd.DataFrame:
    """Read a CSV / TSV / Excel file. Raises ValueError with a readable message instead of a library traceback.

    Blank rows and fully empty columns are removed; the original file is never modified."""
    name = (filename or "").lower()
    try:
        if name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(source)
        elif name.endswith(".tsv"):
            df = pd.read_csv(source, sep="\t")
        else:
            df = pd.read_csv(source)
            if df.shape[1] == 1 and ";" in str(df.columns[0]):   # European-style semicolon CSV
                if hasattr(source, "seek"):
                    source.seek(0)
                df = pd.read_csv(source, sep=";")
    except pd.errors.EmptyDataError as e:
        raise ValueError("The file has no data in it.") from e
    except UnicodeDecodeError as e:
        raise ValueError("The file is not readable text. Save it as UTF-8 CSV and try again.") from e
    except Exception as e:  # parser / engine errors: show the cause, not a traceback
        raise ValueError(f"Could not read the file: {e}") from e

    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ValueError("The file contains no usable rows.")
    return df.reset_index(drop=True)


def check_dataset(X: pd.DataFrame, y) -> Validation:
    """Checks that need the features and the target together (run after the user picks the target)."""
    v = Validation()
    y = pd.Series(np.asarray(y))
    if X.shape[1] == 0:
        v.errors.append("No feature columns are left once the target is removed. Choose a different target column.")
    if len(X) < MIN_ROWS:
        v.errors.append(f"Only {len(X)} usable rows. At least {MIN_ROWS} are needed for reliable splits and statistics.")

    counts = y.value_counts()
    if counts.size < 2:
        v.errors.append("The target column has a single distinct value, so there is nothing to predict. Choose another target.")
    elif counts.min() < 2:
        v.errors.append(f"Class '{counts.idxmin()}' has only {int(counts.min())} row, too few to split into train and test. "
                        "Remove or merge rare classes.")
    if counts.size > MAX_CLASSES:
        v.warnings.append(f"The target has {counts.size} distinct values. This looks like a regression target or an ID column; "
                          "classification metrics may not be meaningful.")

    if len(X) > WARN_ROWS:
        v.warnings.append(f"{len(X):,} rows: profiling and experiments will be slow. Use the 'Rows used' option in experiments.")
    all_empty = [str(c) for c in X.columns if X[c].isna().all()]
    if all_empty:
        v.warnings.append(f"Empty column(s) will be ignored by the models: {', '.join(all_empty[:5])}.")
    constant = [str(c) for c in X.columns if X[c].nunique(dropna=True) == 1]
    if constant:
        v.warnings.append(f"Constant column(s) carry no information: {', '.join(constant[:5])}.")
    half_empty = [str(c) for c in X.columns if X[c].isna().mean() > 0.5]
    if half_empty:
        v.warnings.append(f"More than half of the values are missing in: {', '.join(half_empty[:5])}.")
    # ID-like text columns (unique per row) cannot generalise. Continuous numbers are unique too, so only text is flagged.
    id_like = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])
               and len(X) > 50 and X[c].nunique(dropna=True) == len(X)]
    if id_like:
        v.warnings.append(f"Possible ID column(s) (unique for every row): {', '.join(id_like[:5])}. Consider removing them.")
    return v


def stratified_subsample(X: pd.DataFrame, y, max_rows: int | None, seed: int = 0):
    """Subsample to about `max_rows` rows while keeping every class (each class keeps at least 2 rows).

    Used to make experiments fast without ever losing a class, which would break stratified splitting."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    n = len(X)
    if not max_rows or n <= max_rows:
        return X, y
    frac = max_rows / n
    rng = np.random.default_rng(seed)
    picked = []
    for _, pos in pd.Series(np.arange(n)).groupby(y.to_numpy()):
        pos = pos.to_numpy()
        k = min(len(pos), max(2, int(round(len(pos) * frac))))
        picked.append(rng.choice(pos, k, replace=False))
    idx = np.sort(np.concatenate(picked))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def estimate_fits(n_strategies: int, n_models: int, n_seeds: int, n_scenarios: int, include_clean: bool = True) -> int:
    """Number of model fits an experiment will run. 'baseline' is always added; 'clean' is added when requested."""
    scen = n_scenarios + (1 if include_clean else 0)
    return (n_strategies + 1) * n_models * n_seeds * max(scen, 1)
