"""Experiment runner. Protocol (identical for every cell of the grid):

  1. Stratified train/test split with the experiment seed. The TEST set is never touched by corruption
     (unless corrupt_test=True) and never used to fit anything -> measures train-data-quality impact on clean reality.
  2. Corruption is applied to TRAIN ONLY (so duplicates cannot leak across the split).
  3. Strategy: row-level cleaning on train, then a pipeline whose statistics are learned from train only.
  4. Model fit; metrics on the clean test set; wall-clock cost recorded.
"""
from __future__ import annotations
import time
import itertools
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.pipeline import Pipeline as ImbPipeline

from ..corruption.simulator import apply_corruptions, scenario_name, decoy_leak_column, LEAK_COL
from ..remediation.strategies import get_strategy, build_preprocessor, prepare_train, build_sampler
from ..models.zoo import build_model, MODEL_NAMES
from ..profiling.profiler import quick_meta_features
from .metrics import compute_metrics


def run_single(X_tr, y_tr, X_te, y_te, strategy, model_name: str, seed: int) -> dict:
    strategy = get_strategy(strategy)
    t0 = time.perf_counter()
    X_c, y_c, dropped, rep = prepare_train(strategy, X_tr, y_tr, seed)
    X_te_ = X_te.drop(columns=[c for c in dropped if c in X_te.columns])
    pre = build_preprocessor(strategy, X_c, seed)
    sampler = build_sampler(strategy, y_c, seed)
    model = build_model(model_name, seed, y_c, class_weight=(strategy.imbalance == "class_weight"))
    steps = [("prep", pre)] + ([("sampler", sampler)] if sampler is not None else []) + [("model", model)]
    pipe = ImbPipeline(steps)
    pipe.fit(X_c, y_c)
    fit_time = time.perf_counter() - t0
    t1 = time.perf_counter()
    proba = pipe.predict_proba(X_te_)
    pred_time = time.perf_counter() - t1
    if proba.shape[1] != len(np.unique(y_te)) and proba.shape[1] < 2:
        raise RuntimeError("degenerate training labels")
    m = compute_metrics(y_te, proba)
    m.update(train_time=fit_time, inference_time=pred_time, n_train_used=rep["n_out"], n_dropped_cols=len(dropped))
    return m


def _unit(dataset_name, X, y_enc, specs, seed, strategies, models, test_size, corrupt_test, with_meta, sc_name=None):
    """One (dataset, scenario, seed) unit: split, corrupt, then evaluate every strategy x model."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=test_size, stratify=y_enc, random_state=seed)
    X_tr, X_te = X_tr.reset_index(drop=True), X_te.reset_index(drop=True)
    Xc, yc, log, info = apply_corruptions(X_tr, y_tr, specs, seed)
    X_te_ = X_te
    if info["has_leak"]:
        X_te_ = decoy_leak_column(X_te, Xc[LEAK_COL], np.random.default_rng(seed + 7))
    if corrupt_test:
        non_leak = [s for s in specs if s["type"] != "leakage"]
        if non_leak:
            X_te_, y_te_c, _, _ = apply_corruptions(X_te, y_te, [s for s in non_leak if s["type"] != "duplicates"], seed + 13)
            if info["has_leak"]: X_te_ = decoy_leak_column(X_te_, Xc[LEAK_COL], np.random.default_rng(seed + 7))
            y_te = y_te_c
    meta = quick_meta_features(Xc, yc, seed) if with_meta else {}
    rows = []
    sc = sc_name or scenario_name(specs)
    for st, mdl in itertools.product(strategies, models):
        base = {"dataset": dataset_name, "scenario": sc, "seed": seed, "strategy": get_strategy(st).name, "model": mdl,
                "corruption_type": "+".join(s["type"] for s in specs) or "clean",
                "level": float(specs[0].get("rate", specs[0].get("strength", 0))) if len(specs) == 1 else (np.nan if specs else 0.0)}
        try:
            base.update(run_single(Xc, yc, X_te_, y_te, st, mdl, seed)); base["status"] = "ok"
        except Exception as e:  # keep the grid alive; failures are recorded, never silently dropped
            base.update({"status": f"error: {type(e).__name__}: {str(e)[:120]}"})
        base.update({f"meta_{k}": v for k, v in meta.items()})
        rows.append(base)
    return rows


def run_grid(datasets: dict, scenarios: list[list[dict]], strategies: list[str], models: list[str] = MODEL_NAMES,
             seeds=(0, 1, 2), test_size: float = 0.3, n_jobs: int = 1, corrupt_test: bool = False,
             with_meta: bool = True, include_clean: bool = True, verbose: bool = True,
             mlflow_experiment: str | None = None, ablation_strategies: list[str] | None = None,
             ablation_scenarios: list[str] | None = None) -> pd.DataFrame:
    """datasets: {name: (X, y)}. scenarios: list of spec-lists. 'baseline' is always evaluated (needed for gains)."""
    strategies = list(dict.fromkeys(["baseline"] + list(strategies)))
    # scenarios: list of spec-lists, or {"name":..., "specs": [...]} dicts (name is kept verbatim in results)
    norm = [(s["name"], s["specs"]) if isinstance(s, dict) else (scenario_name(s), s) for s in scenarios]
    scen = ([("clean", [])] if include_clean else []) + [(n, sp) for n, sp in norm if sp]
    jobs = []
    for dname, (X, y) in datasets.items():
        y_enc = LabelEncoder().fit_transform(np.asarray(y))
        for (sname, specs), seed in itertools.product(scen, seeds):
            sts = list(strategies)
            if ablation_strategies and sname in (ablation_scenarios or []):
                sts = list(dict.fromkeys(sts + ["full"] + list(ablation_strategies)))
            jobs.append((dname, X, y_enc, specs, seed, sts, sname))
    if verbose: print(f"[dqil] {len(jobs)} units, {sum(len(j[-2]) for j in jobs)*len(models)} fits")
    out = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_unit)(d, X, y, sp, sd, sts, models, test_size, corrupt_test, with_meta, sn)
                                             for d, X, y, sp, sd, sts, sn in jobs)
    df = pd.DataFrame([r for rows in out for r in rows])
    if verbose and (df["status"] != "ok").any():
        print(f"[dqil] WARNING: {(df['status'] != 'ok').sum()} failed fits (see 'status' column)")
    if mlflow_experiment:
        _log_mlflow(df, mlflow_experiment)
    return df


def _log_mlflow(df: pd.DataFrame, experiment: str):
    try:
        import mlflow
    except ImportError:
        print("[dqil] mlflow not installed; skipping tracking"); return
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="grid"):
        for _, r in df[df.status == "ok"].iterrows():
            with mlflow.start_run(nested=True, run_name=f"{r.dataset}|{r.scenario}|{r.strategy}|{r.model}|s{r.seed}"):
                mlflow.log_params({k: r[k] for k in ["dataset", "scenario", "strategy", "model", "seed"]})
                mlflow.log_metrics({k: r[k] for k in ["accuracy", "f1", "roc_auc", "ece", "train_time"] if pd.notna(r[k])})


def refresh_meta(df: pd.DataFrame, datasets: dict, scenarios: list, test_size: float = 0.3) -> pd.DataFrame:
    """Recompute meta_* descriptors of the corrupted training sets (deterministic given dataset/scenario/seed) WITHOUT refitting
    any model. Lets the meta-feature definition evolve without invalidating expensive result tables."""
    specs_by_name = {(s["name"] if isinstance(s, dict) else scenario_name(s)): (s["specs"] if isinstance(s, dict) else s) for s in scenarios}
    specs_by_name["clean"] = []
    cache = {}
    df = df.drop(columns=[c for c in df.columns if c.startswith("meta_")]).copy()
    for (dn, sc, sd), _ in df.groupby(["dataset", "scenario", "seed"]):
        X, y = datasets[dn]
        y_enc = LabelEncoder().fit_transform(np.asarray(y))
        X_tr, _, y_tr, _ = train_test_split(X, y_enc, test_size=test_size, stratify=y_enc, random_state=sd)
        Xc, yc, _, _ = apply_corruptions(X_tr.reset_index(drop=True), y_tr, specs_by_name[sc], sd)
        cache[(dn, sc, sd)] = {f"meta_{k}": v for k, v in quick_meta_features(Xc, yc, sd).items()}
    meta = pd.DataFrame([{"dataset": k[0], "scenario": k[1], "seed": k[2], **v} for k, v in cache.items()])
    return df.merge(meta, on=["dataset", "scenario", "seed"], how="left")
