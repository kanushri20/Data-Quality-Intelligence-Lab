"""Automated data-quality profiler. Never mutates the input; every finding is explained and quantified."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from ..utils import split_columns, normalize_text, row_keys, SENTINELS, NUMERIC_SENTINELS
from ..remediation.label_noise import find_label_issues

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2, "passed": 3}


@dataclass
class Issue:
    severity: str          # critical | warning | info | passed
    code: str
    message: str
    detail: dict = field(default_factory=dict)


@dataclass
class ProfileReport:
    n_rows: int
    n_features: int
    missing_pct: float
    duplicate_rows: int
    near_duplicate_rows: int
    issues: list
    column_stats: pd.DataFrame
    dimension_scores: dict
    quality_score: float
    meta: dict

    def issues_frame(self) -> pd.DataFrame:
        df = pd.DataFrame([{"severity": i.severity, "code": i.code, "message": i.message} for i in self.issues])
        if len(df):
            df = df.sort_values("severity", key=lambda s: s.map(SEVERITY_ORDER)).reset_index(drop=True)
        return df

    def summary(self) -> dict:
        return {"records": self.n_rows, "features": self.n_features, "missing_pct": round(self.missing_pct, 3),
                "duplicate_records": self.duplicate_rows, "near_duplicates": self.near_duplicate_rows,
                "quality_score": round(self.quality_score, 1)}


def _single_feature_power(x: pd.Series, y: np.ndarray, binary: bool, seed: int) -> float:
    """Cross-validated predictive power of ONE feature (ROC-AUC if binary, else balanced accuracy)."""
    if pd.api.types.is_numeric_dtype(x):
        v = x.astype(float).to_numpy()
    else:
        v = pd.factorize(x.astype(object))[0].astype(float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 0.0).reshape(-1, 1)
    clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=seed)
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    try:
        if binary:
            p = cross_val_predict(clf, v, y, cv=skf, method="predict_proba")[:, 1]
            return float(roc_auc_score(y, p))
        return float(balanced_accuracy_score(y, cross_val_predict(clf, v, y, cv=skf)))
    except ValueError:
        return 0.5


def estimate_label_noise(X: pd.DataFrame, y: np.ndarray, seed: int = 0, max_rows: int = 3000) -> float:
    """Fraction of rows flagged as likely mislabelled by out-of-sample confident-learning.
    NB: includes irreducible (Bayes) error, so treat as an upper-bound indicator, not a ground truth."""
    if len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], np.asarray(y)[idx]
    Xo = X.copy()
    for c in Xo.columns:
        if not pd.api.types.is_numeric_dtype(Xo[c]):
            Xo[c] = pd.factorize(Xo[c].astype(object))[0]
    y = np.asarray(y)
    if np.bincount(y).min() < 6:
        return float("nan")
    clf = HistGradientBoostingClassifier(max_iter=60, max_depth=4, random_state=seed)
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, Xo, y, cv=skf, method="predict_proba")
    return float(find_label_issues(proba, y).mean())


def quick_meta_features(X: pd.DataFrame, y, seed: int = 0, with_label_noise: bool = True) -> dict:
    """Cheap numeric descriptors of dataset quality, used as inputs to the remediation recommender."""
    y = np.asarray(y)
    num, cat = split_columns(X)
    n = len(X)
    out = {"log_n_rows": float(np.log10(max(n, 1))), "n_features": float(X.shape[1]),
           "frac_categorical": len(cat) / max(X.shape[1], 1),
           "missing_rate": float(X.isna().to_numpy().mean()),
           "exact_dup_rate": float(X.assign(_y=y).duplicated().mean()),
           "minority_ratio": float(np.bincount(y).min() / n) if n else 0.0}
    if num:
        A = X[num].astype(float)
        q1, q3 = A.quantile(0.25), A.quantile(0.75)
        iqr = (q3 - q1).replace(0, np.nan)
        far = ((A < q1 - 3 * iqr) | (A > q3 + 3 * iqr)).to_numpy()
        out["extreme_outlier_rate"] = float(far.mean())
        yy = pd.Series(y.astype(float), index=A.index)
        out["max_abs_target_corr"] = float(A.fillna(A.median()).corrwith(yy).abs().max(skipna=True)) if len(np.unique(y)) > 1 else 0.0
        sd = A.std().replace(0, np.nan)
        out["max_abs_z"] = float(np.nanmax(np.abs((A - A.mean()) / sd).to_numpy())) if A.notna().any().any() else 0.0
    else:
        out["extreme_outlier_rate"], out["max_abs_z"], out["max_abs_target_corr"] = 0.0, 0.0, 0.0
    if cat:
        groups = 0
        for c in cat:
            vals = X[c].dropna().astype(str).unique()
            groups += len(vals) - len({normalize_text(v) for v in vals})
        out["cat_inconsistency"] = groups / len(cat)
    else:
        out["cat_inconsistency"] = 0.0
    out["label_noise_est"] = estimate_label_noise(X, y, seed) if with_label_noise else float("nan")
    if not np.isfinite(out["label_noise_est"]):
        out["label_noise_est"] = 0.0
    return out


def profile(X: pd.DataFrame, y, target_name: str = "target", constraints: dict | None = None,
            seed: int = 0, run_label_noise: bool = True, run_leakage: bool = True) -> ProfileReport:
    """Profile a dataset. `constraints` = {col: {"min":..,"max":..}} or {col: {"allowed": [...]}}."""
    y_arr = pd.factorize(pd.Series(np.asarray(y)))[0]
    n, p = X.shape
    num, cat = split_columns(X)
    issues: list[Issue] = []
    rng = np.random.default_rng(seed)

    # ---------- missingness ----------
    miss = X.isna().mean()
    total_missing = float(X.isna().to_numpy().mean() * 100)
    if total_missing > 0:
        sev = "critical" if total_missing > 30 else "warning"
        worst = miss[miss > 0].sort_values(ascending=False).head(5)
        issues.append(Issue(sev, "missing_values", f"{total_missing:.1f}% of cells are missing across {(miss>0).sum()} columns "
                            f"(worst: {', '.join(f'{c} {v:.0%}' for c, v in worst.items())}).",
                            {"per_column": miss[miss > 0].to_dict()}))
        informative = []
        for c in miss[miss > 0.01].index:
            ind = X[c].isna().to_numpy().astype(int)
            tab = pd.crosstab(ind, y_arr)
            if tab.shape[0] == 2 and tab.shape[1] >= 2 and (tab.to_numpy() >= 1).all():
                if chi2_contingency(tab)[1] < 0.01:
                    informative.append(c)
        if informative:
            issues.append(Issue("warning", "missing_not_random", "Missingness is statistically associated with the target "
                                f"in: {', '.join(informative[:6])}. Not MCAR: simple imputation may bias results; "
                                "consider missing-indicator features.", {"columns": informative}))
    else:
        issues.append(Issue("passed", "missing_values", "No missing values."))

    # ---------- duplicates ----------
    exact = int(X.assign(_y=y_arr).duplicated().sum())
    near_keys = row_keys(X, y_arr, quantize=0.01)
    near = int(near_keys.duplicated().sum())
    near_only = max(near - exact, 0)
    if exact:
        issues.append(Issue("warning" if exact / n < 0.1 else "critical", "duplicates",
                            f"{exact:,} exact duplicate records ({exact/n:.1%}).", {"count": exact}))
    else:
        issues.append(Issue("passed", "duplicates", "No exact duplicate records."))
    if near_only > 0.005 * n:
        issues.append(Issue("info", "near_duplicates", f"{near_only:,} additional near-duplicates (numerics within 1% of a std, "
                            "text normalised).", {"count": near_only}))
    fkeys = row_keys(X, None, quantize=0.01)
    conflicts = int(pd.DataFrame({"k": fkeys, "y": y_arr}).groupby("k")["y"].nunique().gt(1).sum())
    if conflicts:
        issues.append(Issue("warning", "conflicting_duplicates", f"{conflicts:,} feature-identical groups carry different labels "
                            "(direct evidence of label inconsistency).", {"groups": conflicts}))

    # ---------- outliers ----------
    outlier_frac = {}
    iso_frac = float("nan")
    if num:
        A = X[num].astype(float)
        q1, q3 = A.quantile(0.25), A.quantile(0.75)
        iqr = (q3 - q1).replace(0, np.nan)
        mild = ((A < q1 - 1.5 * iqr) | (A > q3 + 1.5 * iqr)).mean()
        extreme = ((A < q1 - 3 * iqr) | (A > q3 + 3 * iqr)).mean()
        z = ((A - A.mean()) / A.std().replace(0, np.nan)).abs()
        zf = (z > 3).mean()
        outlier_frac = {c: {"iqr_1.5": float(mild[c]), "iqr_3": float(extreme[c]), "z>3": float(zf[c])} for c in num}
        M = A.fillna(A.median()).to_numpy()
        if len(M) > 20000:
            M = M[rng.choice(len(M), 20000, replace=False)]
        iso = IsolationForest(n_estimators=100, contamination="auto", random_state=seed).fit(M)
        iso_frac = float((iso.predict(M) == -1).mean())
        heavy = [c for c in num if extreme[c] > 0.01 or zf[c] > 0.03]
        if heavy:
            issues.append(Issue("warning", "outliers", f"{len(heavy)} outlier-heavy numeric feature(s): {', '.join(heavy[:6])}. "
                                f"Isolation Forest flags {iso_frac:.1%} of rows.", {"columns": heavy, "iso_frac": iso_frac}))
        else:
            issues.append(Issue("passed", "outliers", f"No outlier-heavy features (Isolation Forest flags {iso_frac:.1%} of rows)."))

    # ---------- class balance ----------
    counts = np.bincount(y_arr)
    minority = float(counts.min() / n)
    if len(counts) > 1:
        if minority < 0.01:
            issues.append(Issue("critical", "class_imbalance", f"Extreme class imbalance: minority class is {minority:.2%} of rows.",
                                {"counts": counts.tolist()}))
        elif minority < 0.15:
            issues.append(Issue("warning", "class_imbalance", f"Class imbalance: minority class is {minority:.1%} of rows.",
                                {"counts": counts.tolist()}))
        else:
            issues.append(Issue("passed", "class_imbalance", f"Class balance acceptable (minority {minority:.1%})."))

    # ---------- validity ----------
    invalid_cells = 0
    problems = []
    if num:
        inf_ct = int(np.isinf(X[num].astype(float).to_numpy()).sum())
        if inf_ct:
            problems.append(f"{inf_ct} infinite values"); invalid_cells += inf_ct
        for c in num:
            vc = X[c].value_counts(normalize=True, dropna=True)
            hit = [v for v in vc.index if v in NUMERIC_SENTINELS and vc[v] > 0.02 and X[c].nunique() > 20]
            if hit:
                problems.append(f"{c}: suspicious sentinel {hit[0]} ({vc[hit[0]]:.1%})"); invalid_cells += int(vc[hit[0]] * n)
    for c in cat:
        s = X[c].dropna().astype(str).str.strip().str.casefold()
        k = int(s.isin(SENTINELS).sum())
        if k:
            problems.append(f"{c}: {k} placeholder strings (e.g. '?', 'N/A')"); invalid_cells += k
        if X[c].nunique() == n and n > 50:
            problems.append(f"{c}: unique ID-like column")
    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    if const:
        problems.append(f"constant columns: {', '.join(const[:5])}")
    for c, rule in (constraints or {}).items():
        if c not in X.columns:
            continue
        bad = 0
        if "min" in rule: bad += int((X[c] < rule["min"]).sum())
        if "max" in rule: bad += int((X[c] > rule["max"]).sum())
        if "allowed" in rule: bad += int((~X[c].isin(rule["allowed"]) & X[c].notna()).sum())
        if bad:
            problems.append(f"{c}: {bad} constraint violations"); invalid_cells += bad
    if problems:
        issues.append(Issue("warning", "invalid_values", "Invalid/suspicious values: " + "; ".join(problems[:6]) + ".", {"problems": problems}))
    else:
        issues.append(Issue("passed", "schema", "Schema/constraint validation passed."))

    # ---------- inconsistent categories ----------
    incons = {}
    for c in cat:
        groups: dict[str, set] = {}
        for v in X[c].dropna().astype(str).unique():
            groups.setdefault(normalize_text(v), set()).add(v)
        bad = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
        if bad:
            incons[c] = bad
    if incons:
        ex = next(iter(incons.items()))
        issues.append(Issue("warning", "inconsistent_categories", f"{sum(len(v) for v in incons.values())} category groups have multiple "
                            f"spellings across {len(incons)} column(s), e.g. {ex[0]}: {list(ex[1].values())[0][:3]}.", {"columns": incons}))
    elif cat:
        issues.append(Issue("passed", "categories", "Categorical values are consistently spelled."))

    # ---------- leakage ----------
    leak_candidates = []
    if run_leakage and len(counts) > 1:
        binary = len(counts) == 2
        tname = str(target_name).casefold()
        for c in X.columns:
            if tname and tname != "target" and tname in str(c).casefold():
                leak_candidates.append((c, 1.0, "name matches target"))
                continue
            sc = _single_feature_power(X[c], y_arr, binary, seed)
            if sc >= 0.97:
                leak_candidates.append((c, sc, "single-feature score"))
        crit = [t for t in leak_candidates if t[1] >= 0.99]
        if crit:
            issues.append(Issue("critical", "target_leakage", "Target leakage candidate(s): " +
                                ", ".join(f"{c} (CV score {s:.3f})" for c, s, _ in crit[:5]) +
                                ". A single feature almost perfectly predicts the target; verify it is available at prediction time.",
                                {"candidates": crit}))
        elif leak_candidates:
            issues.append(Issue("warning", "target_leakage", "Suspiciously predictive feature(s): " +
                                ", ".join(f"{c} ({s:.3f})" for c, s, _ in leak_candidates[:5]) + ".", {"candidates": leak_candidates}))
        else:
            issues.append(Issue("passed", "target_leakage", "No single-feature leakage candidates."))

    # ---------- label noise ----------
    ln = float("nan")
    if run_label_noise and len(counts) > 1:
        ln = estimate_label_noise(X, y_arr, seed)
        if np.isfinite(ln):
            sev = "warning" if ln > 0.08 else "info" if ln > 0.03 else "passed"
            issues.append(Issue(sev, "label_noise", f"Confident-learning flags ~{ln:.1%} of labels as suspect "
                                "(upper-bound indicator; includes irreducible error).", {"estimate": ln}))

    # ---------- per-column table ----------
    rows = []
    for c in X.columns:
        r = {"column": c, "dtype": "numeric" if c in num else "categorical", "missing_%": round(miss[c] * 100, 2),
             "unique": int(X[c].nunique())}
        if c in num:
            r["iqr_extreme_%"] = round(outlier_frac[c]["iqr_3"] * 100, 2)
        rows.append(r)
    col_stats = pd.DataFrame(rows)

    # ---------- scores (0-1 per dimension) ----------
    dims = {
        "completeness": 1 - total_missing / 100,
        "uniqueness": 1 - exact / n,
        "validity": 1 - min(invalid_cells / (n * max(p, 1)), 1),
        "consistency": 1 - (sum(len(v) for v in incons.values()) / max(len(cat), 1) / 5 if cat else 0),
        "outlier_health": 1 - float(np.mean([v["iqr_3"] for v in outlier_frac.values()]) if outlier_frac else 0) * 5,
        "label_reliability": 1 - (0 if not np.isfinite(ln) else min(ln, 1)),
    }
    dims = {k: float(np.clip(v, 0, 1)) for k, v in dims.items()}
    n_crit = sum(i.severity == "critical" for i in issues)
    score = float(np.clip(100 * np.mean(list(dims.values())) - 10 * n_crit, 0, 100))
    meta = quick_meta_features(X, y_arr, seed, with_label_noise=False)
    meta["label_noise_est"] = 0.0 if not np.isfinite(ln) else ln
    return ProfileReport(n, p, total_missing, exact, near, issues, col_stats, dims, score, meta)
