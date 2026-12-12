"""Statistical analysis engine: bootstrap CIs, paired tests, effect sizes, multiple-comparison control,
ablations, sensitivity analysis and ANOVA. Seeds are the unit of replication (paired by dataset/scenario/model/seed)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

KEYS = ["dataset", "scenario", "model", "seed"]


def _holm_within(df: pd.DataFrame, family: list[str], col: str = "p_ttest") -> pd.Series:
    """Holm adjustment within each family (e.g. one dataset x scenario) instead of over the whole grid."""
    out = pd.Series(np.nan, index=df.index)
    for _, idx in df.groupby(family).groups.items():
        out.loc[idx] = multipletests(df.loc[idx, col].fillna(1.0), method="holm")[1]
    return out


def ok(df): return df[df["status"] == "ok"] if "status" in df else df


def bootstrap_ci(x, stat=np.mean, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(stat(x)) if len(x) else np.nan,) * 2
    rng = np.random.default_rng(seed)
    if stat is np.mean:
        # Vectorised fast path (~100x faster). Bit-identical to the loop below: same draws, same order.
        bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    else:
        bs = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n_boot)])
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_test(a, b) -> dict:
    """Paired comparison of b vs a (positive = b better). Returns mean diff, bootstrap CI, t & Wilcoxon p, Cohen's d_z."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b); d = (b - a)[m]
    n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()) if n else np.nan}
    if n < 2:
        return {**out, "ci_low": np.nan, "ci_high": np.nan, "p_ttest": np.nan, "p_wilcoxon": np.nan, "cohens_dz": np.nan}
    lo, hi = bootstrap_ci(d)
    sd = d.std(ddof=1)
    p_t = stats.ttest_1samp(d, 0.0).pvalue if sd > 0 else (1.0 if d.mean() == 0 else 0.0)
    try:
        p_w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p_w = np.nan
    return {**out, "ci_low": lo, "ci_high": hi, "p_ttest": float(p_t), "p_wilcoxon": float(p_w),
            "cohens_dz": float(d.mean() / sd) if sd > 0 else (0.0 if d.mean() == 0 else np.inf)}


def clean_reference(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    ref = ok(df)[(ok(df).scenario == "clean") & (ok(df).strategy == "baseline")]
    return ref[["dataset", "model", "seed", metric]].rename(columns={metric: f"{metric}_clean"})


def degradation_table(df: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Per (dataset, scenario, model): mean drop vs the clean/baseline reference with bootstrap CI and paired p."""
    d = ok(df); ref = clean_reference(d, metric)
    cur = d[(d.scenario != "clean") & (d.strategy == "baseline")].merge(ref, on=["dataset", "model", "seed"])
    rows = []
    for (ds, sc, md), g in cur.groupby(["dataset", "scenario", "model"]):
        t = paired_test(g[f"{metric}_clean"], g[metric])        # negative mean_diff = degradation
        rows.append({"dataset": ds, "scenario": sc, "model": md, "clean": g[f"{metric}_clean"].mean(), "corrupted": g[metric].mean(),
                     "degradation": -t["mean_diff"], "ci_low": -t["ci_high"], "ci_high": -t["ci_low"],
                     "p_ttest": t["p_ttest"], "p_wilcoxon": t["p_wilcoxon"], "cohens_dz": -t["cohens_dz"], "n_seeds": t["n"]})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = _holm_within(out, ["dataset"])
    return out


def remediation_gains(df: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Gain of each strategy over untreated baseline under the SAME corruption/seed/model (paired)."""
    d = ok(df); base = d[d.strategy == "baseline"][KEYS + [metric, "train_time"]].rename(columns={metric: "base", "train_time": "base_time"})
    cur = d[d.strategy != "baseline"].merge(base, on=KEYS)
    rows = []
    for (ds, sc, md, st), g in cur.groupby(["dataset", "scenario", "model", "strategy"]):
        t = paired_test(g["base"], g[metric])
        rows.append({"dataset": ds, "scenario": sc, "model": md, "strategy": st, "gain": t["mean_diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"],
                     "p_ttest": t["p_ttest"], "p_wilcoxon": t["p_wilcoxon"], "cohens_dz": t["cohens_dz"], "n_seeds": t["n"],
                     "extra_train_time": float((g["train_time"] - g["base_time"]).mean())})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = _holm_within(out, ["dataset", "scenario"])
        out["significant"] = out["p_holm"] < 0.05
    return out


def best_strategy_table(gains: pd.DataFrame, exclude_prefix=("full-",)) -> pd.DataFrame:
    g = gains[~gains.strategy.str.startswith(exclude_prefix)]
    idx = g.groupby(["dataset", "scenario", "model"])["gain"].idxmax()
    return g.loc[idx].sort_values(["dataset", "scenario", "model"]).reset_index(drop=True)


def ablation_table(df: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Contribution of each component of the full pipeline: f1(full) - f1(full minus component), paired over seeds."""
    d = ok(df); full = d[d.strategy == "full"][KEYS + [metric]].rename(columns={metric: "full"})
    rows = []
    for st in [s for s in d.strategy.unique() if s.startswith("full-")]:
        m = d[d.strategy == st][KEYS + [metric]].merge(full, on=KEYS)
        for (ds, sc), g in m.groupby(["dataset", "scenario"]):
            t = paired_test(g[metric], g["full"])       # >0 means the component helps
            rows.append({"dataset": ds, "scenario": sc, "component_removed": st.replace("full-", ""), "contribution": t["mean_diff"],
                         "ci_low": t["ci_low"], "ci_high": t["ci_high"], "p_ttest": t["p_ttest"], "n": t["n"]})
    return pd.DataFrame(rows)


def sensitivity(df: pd.DataFrame, corruption_type: str, metric: str = "f1") -> pd.DataFrame:
    """Slope of `metric` per +10 percentage points of corruption level, per model, with 95% CI (OLS on baseline runs)."""
    d = ok(df); sub = d[(d.strategy == "baseline") & ((d.corruption_type == corruption_type) | (d.scenario == "clean"))].copy()
    sub["level"] = sub["level"].fillna(0.0)
    rows = []
    for md, g in sub.groupby("model"):
        if g["level"].nunique() < 2:
            continue
        r = smf.ols(f"{metric} ~ level", g).fit(); ci = r.conf_int().loc["level"]
        rows.append({"model": md, "slope_per_10pp": r.params["level"] / 10, "ci_low": ci[0] / 10, "ci_high": ci[1] / 10, "p": r.pvalues["level"], "r2": r.rsquared})
    return pd.DataFrame(rows)


def anova_model_x_corruption(df: pd.DataFrame, metric: str = "f1") -> pd.DataFrame:
    """Two-way ANOVA on degradation: does the effect of a corruption depend on the model (interaction)?"""
    deg = degradation_table(df, metric)
    if deg["scenario"].nunique() < 2 or deg["model"].nunique() < 2:
        return pd.DataFrame()
    d = ok(df); ref = clean_reference(d, metric)
    cur = d[(d.scenario != "clean") & (d.strategy == "baseline")].merge(ref, on=["dataset", "model", "seed"])
    cur["deg"] = cur[f"{metric}_clean"] - cur[metric]
    fit = smf.ols("deg ~ C(model) * C(scenario)", cur).fit()
    return sm.stats.anova_lm(fit, typ=2).reset_index().rename(columns={"index": "term"})
