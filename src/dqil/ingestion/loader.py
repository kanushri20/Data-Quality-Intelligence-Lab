"""Dataset ingestion: CSV/Excel upload, built-in datasets, and OpenML-hosted benchmarks."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, load_breast_cancer, fetch_openml


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    description: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_rows(self): return len(self.X)


def load_table(path_or_buffer, filename: str | None = None) -> pd.DataFrame:
    """Load a CSV / TSV / Excel file (path or file-like object). The original is never modified."""
    name = (filename or str(path_or_buffer)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(path_or_buffer)
    if name.endswith(".tsv"):
        return pd.read_csv(path_or_buffer, sep="\t")
    return pd.read_csv(path_or_buffer)


def from_frame(df: pd.DataFrame, target: str, name: str = "uploaded") -> Dataset:
    if target not in df.columns:
        raise KeyError(f"target column '{target}' not found")
    df = df.dropna(subset=[target]).reset_index(drop=True)
    return Dataset(name, df.drop(columns=[target]).copy(), df[target].copy(), meta={"target": target})


def make_synthetic(n: int = 6000, seed: int = 0, imbalance: float = 0.5, n_informative: int = 8,
                   n_noise: int = 4, n_categorical: int = 3, name: str = "synthetic") -> Dataset:
    """Clean mixed-type benchmark with known ground truth (no missing values/duplicates)."""
    rng = np.random.default_rng(seed)
    Xn, y = make_classification(n_samples=n, n_features=n_informative + n_noise, n_informative=n_informative,
                                n_redundant=0, n_clusters_per_class=2, flip_y=0.01, class_sep=1.0,
                                weights=[1 - imbalance, imbalance], random_state=seed)
    cols = {f"num_{i}": Xn[:, i] for i in range(Xn.shape[1])}
    levels = [["low", "mid", "high"], ["red", "green", "blue", "grey"], ["A", "B", "C", "D", "E"]]
    for j in range(n_categorical):
        base = Xn[:, j] + rng.normal(0, 0.8, n)
        k = len(levels[j % 3])
        bins = np.quantile(base, np.linspace(0, 1, k + 1)[1:-1])
        cols[f"cat_{j}"] = np.array(levels[j % 3], dtype=object)[np.digitize(base, bins)]
    X = pd.DataFrame(cols)
    return Dataset(name, X, pd.Series(y, name="target"), "Synthetic mixed-type classification benchmark.")


def load_builtin(name: str, max_rows: int | None = None, seed: int = 0, cache_dir: str = "data/raw") -> Dataset:
    """Names: synthetic, synthetic_imbalanced, breast_cancer (offline);
    adult, bank_marketing, creditcard (downloaded from OpenML, cached)."""
    name = name.lower()
    if name == "synthetic":
        ds = make_synthetic(seed=seed)
    elif name == "synthetic_imbalanced":
        ds = make_synthetic(seed=seed + 1, imbalance=0.08, name="synthetic_imbalanced")
    elif name == "breast_cancer":
        d = load_breast_cancer(as_frame=True)
        ds = Dataset(name, d.data.copy(), d.target.copy(), "Wisconsin diagnostic breast cancer (569 rows).")
    elif name in {"adult", "bank_marketing", "creditcard"}:
        data_id = {"adult": 1590, "bank_marketing": 1461, "creditcard": 1597}[name]
        d = fetch_openml(data_id=data_id, as_frame=True, data_home=cache_dir, parser="auto")
        X = d.data.copy()
        for c in X.columns:                      # OpenML returns pandas 'category'; make plain strings
            if isinstance(X[c].dtype, pd.CategoricalDtype):
                X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        ds = Dataset(name, X, d.target.copy(), f"OpenML dataset {data_id}.")
    else:
        raise ValueError(f"unknown dataset '{name}'")
    if max_rows and len(ds.X) > max_rows:
        idx = (pd.DataFrame({"y": ds.y.values}).groupby("y", group_keys=False)
               .apply(lambda g: g.sample(frac=max_rows / len(ds.X), random_state=seed)).index)
        idx = np.sort(idx.values)
        ds = Dataset(ds.name, ds.X.iloc[idx].reset_index(drop=True), ds.y.iloc[idx].reset_index(drop=True),
                     ds.description, ds.meta)
    return ds
