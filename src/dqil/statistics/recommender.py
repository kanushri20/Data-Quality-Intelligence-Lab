"""Research direction 2: learn which remediation strategy to apply.

Idea: from cheap, label-free (+ one confident-learning) descriptors of a *corrupted training set* and the chosen model family,
predict each candidate strategy's gain over untreated baseline, then pick argmax( predicted_gain - lambda * extra_cost ).
Evaluated with leave-group-out CV (group = dataset|scenario, so no scenario ever appears in both train and test)
against: oracle, best-fixed-strategy, and random choice. Regret = oracle gain - achieved gain.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

META_PREFIX = "meta_"


def build_table(df: pd.DataFrame, metric: str = "f1", candidates: list[str] | None = None) -> pd.DataFrame:
    d = df[df.status == "ok"]
    keys = ["dataset", "scenario", "model", "seed"]
    base = d[d.strategy == "baseline"][keys + [metric, "train_time"]].rename(columns={metric: "base", "train_time": "base_time"})
    cur = d[d.strategy != "baseline"].merge(base, on=keys)
    if candidates is not None:
        cur = cur[cur.strategy.isin(candidates)]
    cur = cur[~cur.strategy.str.startswith("full-")]
    cur = cur.assign(gain=cur[metric] - cur["base"], extra_cost=(cur["train_time"] - cur["base_time"]).clip(lower=0))
    cur["group"] = cur["dataset"] + "|" + cur["scenario"]
    return cur.reset_index(drop=True)


def _features(t: pd.DataFrame, models: list[str], strategies: list[str]) -> np.ndarray:
    meta = [c for c in t.columns if c.startswith(META_PREFIX)]
    M = t[meta].fillna(0).to_numpy(float)
    OM = np.stack([(t.model == m).to_numpy(float) for m in models], 1)
    OS = np.stack([(t.strategy == s).to_numpy(float) for s in strategies], 1)
    return np.hstack([M, OM, OS])


def rule_based_choice(meta: dict) -> str:
    """Transparent, hand-set profile->strategy rules (thresholds fixed a priori, NOT tuned on the results).
    One triggered defect -> its targeted fix; several -> 'full'; none -> 'none' (leave data alone)."""
    def g(k, default=0.0):
        v = meta.get(k, meta.get(META_PREFIX + k, default))
        return default if v is None or v != v else float(v)
    fired = []
    if g("max_abs_target_corr") > 0.9: fired.append("drop_leaky")
    if g("label_noise_est") > 0.07: fired.append("label_clean")
    if g("extreme_outlier_rate") > 0.004: fired.append("outlier_clip")
    if g("exact_dup_rate") > 0.05: fired.append("dedup_exact")
    if g("cat_inconsistency") > 0.0: fired.append("cat_normalize")
    if g("minority_ratio", 0.5) < 0.15: fired.append("imb_smote")
    if len(fired) == 0: return "none"
    return fired[0] if len(fired) == 1 else "full"


class StrategyRecommender:
    def __init__(self, cost_weight: float = 0.0, seed: int = 0):
        self.cost_weight, self.seed = cost_weight, seed

    def fit(self, table: pd.DataFrame):
        self.models_ = sorted(table.model.unique()); self.strategies_ = sorted(table.strategy.unique())
        self.meta_cols_ = [c for c in table.columns if c.startswith(META_PREFIX)]
        self.cost_ = table.groupby("strategy")["extra_cost"].mean().to_dict()
        self.rf_ = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=self.seed, n_jobs=1)
        self.rf_.fit(_features(table, self.models_, self.strategies_), table["gain"].to_numpy())
        return self

    def predict_gain(self, table: pd.DataFrame) -> np.ndarray:
        return self.rf_.predict(_features(table, self.models_, self.strategies_))

    def recommend(self, meta: dict, model: str) -> pd.DataFrame:
        """meta: dict of quick_meta_features(...) of the dataset in hand. Returns strategies ranked by utility."""
        rows = []
        for s in self.strategies_:
            r = {"model": model, "strategy": s, **{f"{META_PREFIX}{k}": v for k, v in meta.items()}}
            rows.append(r)
        t = pd.DataFrame(rows)
        for c in self.meta_cols_:
            if c not in t: t[c] = 0.0
        g = self.predict_gain(t)
        t["predicted_gain"] = g
        t["utility"] = g - self.cost_weight * t["strategy"].map(self.cost_).fillna(0)
        return t[["strategy", "predicted_gain", "utility"]].sort_values("utility", ascending=False).reset_index(drop=True)


def evaluate_recommender(table: pd.DataFrame, cost_weight: float = 0.0, n_splits: int = 5, seed: int = 0) -> dict:
    """Leave-group-out evaluation. Decision unit = (group, model, seed) -> choose one strategy."""
    groups = table["group"].unique()
    n_splits = int(min(n_splits, len(groups)))
    if n_splits < 2:
        raise ValueError("need >= 2 dataset/scenario groups for grouped CV")
    models_, strategies_ = sorted(table.model.unique()), sorted(table.strategy.unique())
    chosen = []
    for tr, te in GroupKFold(n_splits).split(table, groups=table["group"]):
        rec = StrategyRecommender(cost_weight, seed)
        rec.fit(table.iloc[tr])
        T = table.iloc[te].copy()
        T["pred"] = rec.predict_gain(T)
        T["utility"] = T["pred"] - cost_weight * T["strategy"].map(rec.cost_).fillna(0)
        chosen.append(T)
    T = pd.concat(chosen)
    unit = ["group", "model", "seed"]
    pick = T.loc[T.groupby(unit)["utility"].idxmax()]
    oracle = T.loc[T.groupby(unit)["gain"].idxmax()]
    # best FIXED strategy chosen by training-fold-free global mean (optimistic for the baseline -> conservative for us)
    fixed_name = T.groupby("strategy")["gain"].mean().idxmax()
    fixed = T[T.strategy == fixed_name].set_index(unit)["gain"]
    rng = np.random.default_rng(seed)
    rand = T.groupby(unit)["gain"].apply(lambda s: s.iloc[rng.integers(len(s))])
    res = {"recommender_gain": float(pick["gain"].mean()), "oracle_gain": float(oracle["gain"].mean()),
           "best_fixed_gain": float(fixed.mean()), "best_fixed_strategy": fixed_name, "random_gain": float(rand.mean()),
           "no_treatment_gain": 0.0, "n_decisions": int(len(pick)),
           "regret_recommender": float(oracle["gain"].mean() - pick["gain"].mean()),
           "regret_best_fixed": float(oracle["gain"].mean() - fixed.mean()),
           "top1_agreement_with_oracle": float((pick.set_index(unit)["strategy"] == oracle.set_index(unit)["strategy"]).mean()),
           "picks": pick["strategy"].value_counts().to_dict()}
    # transparent rule-based comparator (uses only meta-features; unseen-group safe by construction)
    meta_cols = [c for c in T.columns if c.startswith(META_PREFIX)]
    gains_lookup = T.set_index(unit + ["strategy"])["gain"].to_dict()
    rule_gains = []
    for key, g in T.groupby(unit):
        ch = rule_based_choice(g.iloc[0][meta_cols].to_dict())
        rule_gains.append(0.0 if ch == "none" else gains_lookup.get(key + (ch,), 0.0))
    res["rule_based_gain"] = float(np.mean(rule_gains))
    # paired test: recommender vs best-fixed on the same decisions
    a = fixed.reindex(pick.set_index(unit).index).to_numpy(); b = pick["gain"].to_numpy()
    from .analysis import paired_test
    res["vs_best_fixed"] = paired_test(a, b)
    return res
