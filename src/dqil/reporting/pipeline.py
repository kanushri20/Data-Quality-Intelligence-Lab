"""Turn a raw results table into every analysis artefact (tables, figures, recommender evaluation, PDF)."""
from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from ..statistics import analysis as A
from ..statistics import recommender as R
from . import figures as F
from .report import build_pdf, export_tables


def analyze_results(df: pd.DataFrame, outdir: str = "results", metric: str = "f1", pdf_path: str | None = "reports/research_report.pdf",
                    title: str = "Data Quality Intelligence Lab: Experimental Report",
                    extra_sections: list | None = None) -> dict:
    out = Path(outdir); (out / "figures").mkdir(parents=True, exist_ok=True); (out / "tables").mkdir(parents=True, exist_ok=True)
    d = A.ok(df)
    tabs: dict[str, pd.DataFrame] = {}
    tabs["degradation"] = A.degradation_table(d, metric)
    tabs["remediation_gains"] = A.remediation_gains(d, metric)
    tabs["best_strategy"] = A.best_strategy_table(tabs["remediation_gains"]) if len(tabs["remediation_gains"]) else pd.DataFrame()
    tabs["ablation"] = A.ablation_table(d, metric)
    tabs["anova"] = A.anova_model_x_corruption(d, metric)
    sens = []
    for ct in d[d.scenario != "clean"].corruption_type.unique():
        if "+" in ct: continue
        s = A.sensitivity(d, ct, metric)
        if len(s): sens.append(s.assign(corruption=ct))
    tabs["sensitivity"] = pd.concat(sens) if sens else pd.DataFrame()
    cost = d.groupby(["model"])[["train_time", "inference_time"]].mean().reset_index()
    tabs["compute_cost"] = cost
    tabs["calibration"] = d[d.strategy == "baseline"].groupby(["scenario"])["ece"].mean().reset_index()
    export_tables(tabs, str(out / "tables"))

    figs = {}
    if len(tabs["degradation"]):
        F.heatmap_degradation(tabs["degradation"], str(out / "figures/degradation_heatmap.png"), metric.upper()); figs["heatmap"] = str(out / "figures/degradation_heatmap.png")
    for sc in (tabs["remediation_gains"].scenario.unique() if len(tabs["remediation_gains"]) else []):
        fp = str(out / f"figures/gains_{sc}.png"); F.bar_gains(tabs["remediation_gains"], sc, fp, metric.upper()); figs[f"gains_{sc}"] = fp
    for ct in tabs["sensitivity"].get("corruption", pd.Series(dtype=str)).unique():
        fp = str(out / f"figures/sensitivity_{ct}.png"); F.line_sensitivity(d, ct, fp, metric); figs[f"sens_{ct}"] = fp

    rec = None
    try:
        table = R.build_table(d, metric)
        if table["group"].nunique() >= 4 and len([c for c in table.columns if c.startswith("meta_")]):
            rec = {lam: R.evaluate_recommender(table, cost_weight=lam) for lam in (0.0, 0.01)}
            F.recommender_bars(rec[0.0], str(out / "figures/recommender.png")); figs["recommender"] = str(out / "figures/recommender.png")
            (out / "tables/recommender_eval.json").write_text(json.dumps(rec, indent=2, default=float))
    except Exception as e:  # report but do not crash the pipeline
        rec = {"error": str(e)}

    if pdf_path:
        Path(pdf_path).parent.mkdir(parents=True, exist_ok=True)
        deg = tabs["degradation"]
        secs = list(extra_sections or []) + [{"heading": "1. Setup", "text": f"{d.dataset.nunique()} dataset(s), {d.scenario.nunique()} scenarios, {d.model.nunique()} models, "
                 f"{d.strategy.nunique()} remediation strategies, {d.seed.nunique()} seeds; {len(d):,} successful fits (primary metric: {metric}). "
                 "Corruption is applied to training data only; evaluation is on a clean held-out test set; all preprocessing statistics are learned from training data only."}]
        if len(deg):
            secs.append({"heading": "2. Performance degradation under corruption (baseline pipeline)", "image": figs.get("heatmap"),
                         "table": deg.sort_values("degradation", ascending=False)[["dataset", "scenario", "model", "clean", "corrupted", "degradation", "ci_low", "ci_high", "p_holm"]]})
        bs = tabs["best_strategy"]
        if len(bs):
            secs.append({"heading": "3. Best remediation per dataset / scenario / model", "table": bs[["dataset", "scenario", "model", "strategy", "gain", "ci_low", "ci_high", "p_holm"]],
                         "text": "Gain = paired mean difference in the primary metric vs the untreated baseline under the same corruption, seed and model. p_holm: Holm-adjusted paired t-test."})
        if len(tabs["ablation"]):
            secs.append({"heading": "4. Ablation of the full pipeline", "table": tabs["ablation"]})
        if len(tabs["sensitivity"]):
            secs.append({"heading": "5. Sensitivity (slope per +10 percentage points of corruption)", "table": tabs["sensitivity"]})
        if len(tabs["anova"]):
            secs.append({"heading": "6. Does corruption impact depend on the model? (two-way ANOVA)", "table": tabs["anova"]})
        if rec and "error" not in rec:
            r = rec[0.0]
            secs.append({"heading": "7. Learned remediation recommender (leave-scenario-out)", "image": figs.get("recommender"),
                         "text": f"Mean {metric} gain: learned recommender {r['recommender_gain']:.4f}, rule-based {r.get('rule_based_gain', float('nan')):.4f}, best fixed strategy ({r['best_fixed_strategy']}) {r['best_fixed_gain']:.4f}, "
                                 f"random {r['random_gain']:.4f}, oracle {r['oracle_gain']:.4f} over {r['n_decisions']} decisions. "
                                 f"Recommender vs best fixed: diff {r['vs_best_fixed']['mean_diff']:+.4f} (95% CI {r['vs_best_fixed']['ci_low']:+.4f}, {r['vs_best_fixed']['ci_high']:+.4f}); "
                                 f"paired t p={r['vs_best_fixed']['p_ttest']:.3f}."})
        secs.append({"heading": "8. Compute cost", "table": cost})
        build_pdf(pdf_path, title, secs)
    return {"tables": tabs, "figures": figs, "recommender": rec}
