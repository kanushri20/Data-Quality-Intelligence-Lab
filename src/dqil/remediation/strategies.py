"""Remediation engine. A Strategy is a declarative recipe; applying it is split into
  (1) row-level steps on TRAIN ONLY (dedup, label cleaning)  -> `prepare_train`
  (2) a leakage-safe sklearn/imblearn pipeline whose every statistic (imputation values, scaling, clip bounds,
      SMOTE neighbours) is learned from training data only                                   -> `build_pipeline`
"""
from __future__ import annotations
from dataclasses import dataclass, replace, asdict
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
try:  # scikit-learn >= 1.10 exports IterativeImputer directly (the opt-in import now only warns)
    from sklearn.impute import IterativeImputer  # noqa: F401
except ImportError:
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, PowerTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE

from ..utils import split_columns, normalize_text, row_keys
from .label_noise import find_label_issues, out_of_sample_proba


# ------------------------- transformers -------------------------
class ToFloat(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return pd.DataFrame(X).astype(float).to_numpy()


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip to [q_low, q_high] learned on train; NaNs pass through."""
    def __init__(self, low=0.01, high=0.99): self.low, self.high = low, high
    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(A, self.low, axis=0); self.hi_ = np.nanquantile(A, self.high, axis=0); return self
    def transform(self, X): return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class CategoryCleaner(BaseEstimator, TransformerMixin):
    """Cast to string, optionally normalise spelling (strip/casefold/collapse separators); NaN preserved."""
    def __init__(self, normalize=True): self.normalize = normalize
    def fit(self, X, y=None): return self
    def transform(self, X):
        df = pd.DataFrame(X).astype(object)
        f = normalize_text if self.normalize else str
        return df.apply(lambda col: col.map(lambda v: v if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else f(v))).to_numpy(dtype=object)


# ------------------------- strategy spec -------------------------
@dataclass(frozen=True)
class Strategy:
    name: str
    issue: str = "baseline"            # which defect this primarily targets (for grouping/plots)
    imputer: str = "median"            # mean | median | knn | iterative
    outlier: str = "none"              # none | clip | robust | yeo_johnson
    dedup: str = "none"                # none | exact | near
    imbalance: str = "none"            # none | class_weight | ros | smote
    label_clean: bool = False
    cat_normalize: bool = False
    drop_leaky: bool = False
    description: str = ""

    def to_dict(self): return asdict(self)


def _lib() -> dict[str, Strategy]:
    S = Strategy
    base = S("baseline", "baseline", description="Minimum viable preprocessing: median impute + standard scale + one-hot. No cleaning.")
    lib = [base,
           S("impute_mean", "missing", imputer="mean", description="Mean imputation."),
           S("impute_knn", "missing", imputer="knn", description="KNN imputation (k=5)."),
           S("impute_iterative", "missing", imputer="iterative", description="Iterative (MICE-style) imputation."),
           S("outlier_clip", "outliers", outlier="clip", description="Winsorise to 1st/99th percentile."),
           S("outlier_robust", "outliers", outlier="robust", description="Robust (median/IQR) scaling."),
           S("outlier_yeojohnson", "outliers", outlier="yeo_johnson", description="Yeo-Johnson power transform."),
           S("dedup_exact", "duplicates", dedup="exact", description="Drop exact duplicate rows (train only)."),
           S("dedup_near", "duplicates", dedup="near", description="Drop near-duplicates (quantised numerics, normalised text)."),
           S("cat_normalize", "categories", cat_normalize=True, description="Normalise category spelling/case/whitespace."),
           S("imb_class_weight", "imbalance", imbalance="class_weight", description="Cost-sensitive class weights."),
           S("imb_ros", "imbalance", imbalance="ros", description="Random oversampling (train only)."),
           S("imb_smote", "imbalance", imbalance="smote", description="SMOTE oversampling (train only)."),
           S("label_clean", "label_noise", label_clean=True, description="Drop training rows flagged by confident learning."),
           S("drop_leaky", "leakage", drop_leaky=True, description="Drop features whose single-feature CV AUC >= 0.97 (train only)."),
           ]
    full = S("full", "all", imputer="median", outlier="clip", dedup="exact", cat_normalize=True, label_clean=True, drop_leaky=True,
             description="Everything combined (dedup + category normalisation + clipping + label cleaning + leak drop).")
    lib.append(full)
    # ablations: full minus one component
    lib += [replace(full, name="full-dedup", dedup="none"), replace(full, name="full-clip", outlier="none"),
            replace(full, name="full-catnorm", cat_normalize=False), replace(full, name="full-labelclean", label_clean=False),
            replace(full, name="full-leakdrop", drop_leaky=False)]
    return {s.name: s for s in lib}


STRATEGY_LIBRARY = _lib()


def get_strategy(name_or_obj) -> Strategy:
    return name_or_obj if isinstance(name_or_obj, Strategy) else STRATEGY_LIBRARY[name_or_obj]


# ------------------------- application -------------------------
def build_preprocessor(strategy: Strategy, X: pd.DataFrame, seed: int = 0) -> ColumnTransformer:
    num, cat = split_columns(X)
    imp = {"mean": SimpleImputer(strategy="mean"), "median": SimpleImputer(strategy="median"),
           "knn": KNNImputer(n_neighbors=5), "iterative": IterativeImputer(max_iter=5, random_state=seed, sample_posterior=False)}[strategy.imputer]
    steps = [("float", ToFloat())]
    if strategy.outlier == "clip":
        steps.append(("clip", Winsorizer()))
    steps.append(("impute", imp))
    if strategy.outlier == "yeo_johnson":
        steps.append(("power", PowerTransformer(method="yeo-johnson", standardize=True)))
    steps.append(("scale", RobustScaler() if strategy.outlier == "robust" else StandardScaler()))
    transformers = []
    if num:
        transformers.append(("num", ImbPipeline(steps), num))
    if cat:
        transformers.append(("cat", ImbPipeline([("clean", CategoryCleaner(strategy.cat_normalize)),
                                                 ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                                                 ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False))]), cat))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


def prepare_train(strategy: Strategy, X: pd.DataFrame, y: np.ndarray, seed: int = 0, max_label_drop: float = 0.3):
    """Row-level/column-level cleaning fitted on TRAIN only. Returns (X, y, dropped_columns, report)."""
    report = {"n_in": len(X)}
    y = np.asarray(y)
    dropped_cols: list[str] = []
    if strategy.drop_leaky:
        from ..profiling.profiler import _single_feature_power
        binary = len(np.unique(y)) == 2
        for c in X.columns:
            if _single_feature_power(X[c], y, binary, seed) >= 0.97:
                dropped_cols.append(c)
        if dropped_cols:
            X = X.drop(columns=dropped_cols)
    if strategy.dedup != "none":
        keys = row_keys(X, y, quantize=0.01 if strategy.dedup == "near" else None)
        keep = ~keys.duplicated().to_numpy()
        X, y = X[keep].reset_index(drop=True), y[keep]
    report["n_after_dedup"] = len(X)
    if strategy.label_clean and len(np.unique(y)) > 1:
        pre = build_preprocessor(strategy, X, seed)
        proba = out_of_sample_proba(ImbPipeline([("prep", pre), ("lr", LogisticRegression(max_iter=300))]), X, y, 5, seed)
        suspect = find_label_issues(proba, y)
        if suspect.mean() <= max_label_drop:
            X, y = X[~suspect].reset_index(drop=True), y[~suspect]
        report["n_label_dropped"] = int(suspect.sum())
    report["n_out"] = len(X)
    return X, y, dropped_cols, report


def build_sampler(strategy: Strategy, y: np.ndarray, seed: int = 0):
    if strategy.imbalance == "ros":
        return RandomOverSampler(random_state=seed)
    if strategy.imbalance == "smote":
        m = np.bincount(y); m = m[m > 0].min()
        return SMOTE(random_state=seed, k_neighbors=int(max(1, min(5, m - 1)))) if m > 1 else RandomOverSampler(random_state=seed)
    return None
