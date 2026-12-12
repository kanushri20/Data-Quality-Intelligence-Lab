"""CLI.   python experiments/run_experiments.py --config configs/quick.yaml --stage run [--datasets synthetic] [--scenario-slice 0:3]
         python experiments/run_experiments.py --config configs/quick.yaml --stage analyze
Raw results are written per (dataset, scenario-slice) so long runs can be split/resumed; `analyze` merges them all."""
import argparse, glob, sys, warnings
from pathlib import Path
import pandas as pd, yaml
warnings.filterwarnings("ignore")
from dqil.ingestion.loader import load_builtin
from dqil.evaluation.runner import run_grid
from dqil.reporting.pipeline import analyze_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment_config.yaml")
    ap.add_argument("--stage", choices=["run", "analyze", "all", "refresh-meta"], default="all")
    ap.add_argument("--datasets", nargs="*"); ap.add_argument("--scenario-slice", default=None, help="a:b")
    ap.add_argument("--out", default="results"); ap.add_argument("--mlflow", default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    raw_dir = Path(a.out) / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    if a.stage in ("run", "all"):
        scen = cfg["scenarios"]
        lo, hi = (map(int, a.scenario_slice.split(":")) if a.scenario_slice else (0, len(scen)))
        scen = scen[lo:hi]
        for name in (a.datasets or cfg["datasets"]):
            ds = load_builtin(name, max_rows=cfg.get("max_rows"))
            res = run_grid({name: (ds.X, ds.y)}, scen, cfg["strategies"], cfg["models"], tuple(cfg["seeds"]),
                           cfg["test_size"], cfg.get("n_jobs", 1), include_clean=(lo == 0),
                           ablation_strategies=cfg.get("ablation_strategies"), ablation_scenarios=cfg.get("ablation_scenarios"),
                           mlflow_experiment=a.mlflow)
            res.to_csv(raw_dir / f"raw_{name}_{lo}-{hi}.csv", index=False)
            print(f"saved {name} {lo}:{hi} ({len(res)} rows)")
    if a.stage == "refresh-meta":
        from dqil.evaluation.runner import refresh_meta
        for f in sorted(glob.glob(str(raw_dir / "raw_*.csv"))):
            d = pd.read_csv(f); name = d.dataset.iloc[0]
            ds = load_builtin(name, max_rows=cfg.get("max_rows"))
            refresh_meta(d, {name: (ds.X, ds.y)}, cfg["scenarios"], cfg["test_size"]).to_csv(f, index=False); print("refreshed", f)
    if a.stage in ("analyze", "all"):
        df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(raw_dir / "raw_*.csv")))], ignore_index=True)
        df.to_csv(Path(a.out) / "tables/all_results.csv", index=False)
        r = analyze_results(df, a.out, cfg.get("metric", "f1"))
        print("analysis complete:", {k: len(v) for k, v in r["tables"].items()})
        if r["recommender"] and "error" not in r["recommender"]:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["recommender"][0.0].items() if k not in ("vs_best_fixed",)})


if __name__ == "__main__":
    main()
