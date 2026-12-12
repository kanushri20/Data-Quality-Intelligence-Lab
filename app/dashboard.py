"""DQIL dashboard.   streamlit run app/dashboard.py"""
import io, tempfile, warnings
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
warnings.filterwarnings("ignore")

from dqil.ingestion.loader import load_table, from_frame, load_builtin
from dqil.profiling.profiler import profile, quick_meta_features
from dqil.corruption.simulator import apply_corruptions, scenario_name
from dqil.remediation.strategies import STRATEGY_LIBRARY
from dqil.evaluation.runner import run_grid
from dqil.models.zoo import MODEL_NAMES, MODEL_LABELS
from dqil.statistics import analysis as A
from dqil.statistics.recommender import rule_based_choice
from dqil.reporting.pipeline import analyze_results

st.set_page_config(page_title="DQIL", layout="wide")
st.title("Data Quality Intelligence Lab")
PAGES = ["1. Dataset overview", "2. Data-quality diagnostics", "3. Corruption experiment", "4. Remediation comparison",
         "5. Model benchmarking", "6. Statistical analysis", "7. Reports & downloads"]
page = st.sidebar.radio("Section", PAGES)
ss = st.session_state

# ---------- sidebar: data source ----------
with st.sidebar:
    st.markdown("---"); st.subheader("Dataset")
    src = st.selectbox("Source", ["Built-in: breast_cancer", "Built-in: synthetic", "Built-in: synthetic_imbalanced", "Upload CSV/Excel"])
    if src.startswith("Built-in"):
        name = src.split(": ")[1]
        if ss.get("ds_name") != name:
            ds = load_builtin(name, max_rows=5000); ss.update(ds_name=name, X=ds.X, y=ds.y, profile=None)
    else:
        up = st.file_uploader("File", type=["csv", "tsv", "xlsx", "xls"])
        if up is not None:
            df = load_table(up, up.name); tgt = st.selectbox("Target column", df.columns, index=len(df.columns) - 1)
            if ss.get("ds_name") != f"{up.name}:{tgt}":
                ds = from_frame(df, tgt, up.name); ss.update(ds_name=f"{up.name}:{tgt}", X=ds.X, y=ds.y, profile=None)
if "X" not in ss:
    st.info("Pick or upload a dataset in the sidebar."); st.stop()
X, y = ss["X"], ss["y"]
yc = pd.factorize(y)[0]
st.sidebar.caption(f"{len(X):,} rows, {X.shape[1]} features, {len(np.unique(yc))} classes. The original data is never modified.")


def get_profile():
    if ss.get("profile") is None:
        with st.spinner("Profiling..."):
            ss["profile"] = profile(X, yc, target_name=str(getattr(y, "name", "target")))
    return ss["profile"]


# ---------- pages ----------
if page == PAGES[0]:
    st.header("Dataset overview")
    c1, c2, c3 = st.columns(3); c1.metric("Records", f"{len(X):,}"); c2.metric("Features", X.shape[1]); c3.metric("Missing cells", f"{X.isna().to_numpy().mean():.1%}")
    st.dataframe(X.head(50), width="stretch")
    st.plotly_chart(px.bar(pd.Series(y).value_counts().rename_axis("class").reset_index(name="count"), x="class", y="count", title="Class distribution"), width="stretch")

elif page == PAGES[1]:
    st.header("Data-quality diagnostics")
    rep = get_profile()
    c = st.columns(5); s = rep.summary()
    c[0].metric("Records", f"{s['records']:,}"); c[1].metric("Features", s["features"]); c[2].metric("Missing", f"{s['missing_pct']:.1f}%")
    c[3].metric("Duplicates", s["duplicate_records"]); c[4].metric("Quality score", s["quality_score"])
    icons = {"critical": "🔴", "warning": "🟠", "info": "🔵", "passed": "🟢"}
    for i in rep.issues: st.markdown(f"{icons[i.severity]} **{i.severity.title()}**: {i.message}")
    dims = pd.Series(rep.dimension_scores).rename_axis("dimension").reset_index(name="score")
    st.plotly_chart(px.bar(dims, x="dimension", y="score", range_y=[0, 1], title="Quality dimensions"), width="stretch")
    st.dataframe(rep.column_stats, width="stretch")
    rec = rule_based_choice(rep.meta)
    st.subheader("Suggested intervention (transparent rules, see docs/methodology.md)")
    st.write(f"**{rec}**: {STRATEGY_LIBRARY[rec].description}" if rec in STRATEGY_LIBRARY else "No intervention suggested: no defect crossed its threshold.")

elif page == PAGES[2]:
    st.header("Corruption experiment controls")
    specs = []
    c = st.columns(3)
    if c[0].checkbox("Missing values"): specs.append({"type": "missing", "rate": c[0].slider("Missing rate", 0.01, 0.5, 0.1), "mechanism": c[0].selectbox("Mechanism", ["MCAR", "MAR"])})
    if c[1].checkbox("Label noise"): specs.append({"type": "label_noise", "rate": c[1].slider("Flip rate", 0.01, 0.4, 0.1)})
    if c[2].checkbox("Duplicate records"): specs.append({"type": "duplicates", "rate": c[2].slider("Duplicate rate", 0.01, 0.5, 0.15)})
    c = st.columns(3)
    if c[0].checkbox("Outliers"): specs.append({"type": "outliers", "rate": c[0].slider("Cell rate", 0.005, 0.1, 0.02), "magnitude": c[0].slider("Magnitude (std)", 3, 20, 8)})
    if c[1].checkbox("Category noise"): specs.append({"type": "category_noise", "rate": c[1].slider("Variant rate", 0.05, 0.6, 0.2)})
    if c[2].checkbox("Target leakage"): specs.append({"type": "leakage", "strength": c[2].slider("Agreement with label", 0.6, 1.0, 0.97)})
    seed = st.number_input("Seed", 0, 9999, 0); ss["specs"] = specs
    if specs:
        Xc, ycor, log, _ = apply_corruptions(X.reset_index(drop=True), yc, specs, int(seed))
        st.success(f"Scenario `{scenario_name(specs)}`: {len(Xc):,} rows. The pristine copy is kept.")
        st.json(log.events)
        with st.spinner("Re-profiling corrupted data..."):
            r2 = profile(Xc, ycor, run_label_noise=True)
        st.dataframe(pd.DataFrame({"original": get_profile().summary(), "corrupted": r2.summary()}))
        st.dataframe(r2.issues_frame(), width="stretch")
    else:
        st.info("Tick one or more corruptions.")

elif page == PAGES[3] or page == PAGES[4]:
    st.header("Remediation comparison" if page == PAGES[3] else "Model benchmarking")
    specs = ss.get("specs", [])
    st.caption(f"Scenario: `{scenario_name(specs)}` (set on page 3). Corruption hits TRAIN only; testing on clean held-out data.")
    c = st.columns(3)
    strategies = c[0].multiselect("Strategies", [s for s in STRATEGY_LIBRARY if s != "baseline" and not s.startswith("full-")], ["impute_knn", "outlier_clip", "label_clean", "full"])
    models = c[1].multiselect("Models", MODEL_NAMES, ["logreg", "rf", "xgb"], format_func=MODEL_LABELS.get)
    seeds = c[2].slider("Seeds", 2, 10, 3); max_rows = st.slider("Max rows used (speed)", 500, 5000, 1500, 250)
    if st.button("Run experiment", type="primary") and models:
        idx = np.random.default_rng(0).choice(len(X), min(max_rows, len(X)), replace=False)
        with st.spinner("Running..."):
            ss["results"] = run_grid({ss["ds_name"][:20]: (X.iloc[idx].reset_index(drop=True), pd.Series(yc[idx]))}, [specs] if specs else [],
                                     strategies, models, tuple(range(seeds)), verbose=False)
    res = ss.get("results")
    if res is not None:
        ok = A.ok(res)
        if (res.status != "ok").any(): st.warning(f"{(res.status != 'ok').sum()} failed fits recorded.")
        if page == PAGES[3]:
            g = A.remediation_gains(ok, "f1")
            if len(g):
                gg = g[g.scenario != "clean"] if (g.scenario != "clean").any() else g
                st.plotly_chart(px.bar(gg.groupby("strategy", as_index=False)["gain"].mean().sort_values("gain"), x="gain", y="strategy", orientation="h",
                                       title="Mean F1 gain vs untreated baseline (avg over models)"), width="stretch")
                st.dataframe(gg.sort_values("gain", ascending=False).round(4), width="stretch")
        else:
            m = ok.groupby(["scenario", "strategy", "model"])[["accuracy", "precision", "recall", "f1", "roc_auc", "ece", "train_time", "inference_time"]].mean().round(4).reset_index()
            st.dataframe(m, width="stretch")
            st.plotly_chart(px.bar(m[m.strategy == "baseline"], x="model", y="f1", color="scenario", barmode="group", title="Baseline F1 by model"), width="stretch")
    else:
        st.info("Click Run experiment.")

elif page == PAGES[5]:
    st.header("Statistical analysis")
    res = ss.get("results")
    up = st.file_uploader("...or load a full results table (e.g. results/tables/all_results.csv)", type="csv")
    if up is not None: res = pd.read_csv(up)
    elif res is None and Path("results/tables/all_results.csv").exists():
        res = pd.read_csv("results/tables/all_results.csv"); st.caption("Showing the shipped reduced experiment.")
    if res is None: st.info("Run an experiment first."); st.stop()
    ok = A.ok(res); metric = st.selectbox("Metric", ["f1", "accuracy", "roc_auc", "balanced_accuracy", "ece"])
    if "clean" in set(ok.scenario):
        deg = A.degradation_table(ok, metric)
        if len(deg):
            st.subheader("Degradation vs clean (baseline pipeline), 95% bootstrap CI, paired tests")
            st.dataframe(deg.round(4), width="stretch")
            st.plotly_chart(px.density_heatmap(deg.groupby(["scenario", "model"], as_index=False)["degradation"].mean(), x="model", y="scenario", z="degradation", color_continuous_scale="Reds"), width="stretch")
    g = A.remediation_gains(ok, metric)
    if len(g):
        st.subheader("Remediation gains (paired over seeds; Holm within dataset x scenario)"); st.dataframe(g.round(4), width="stretch")
        st.caption("With few seeds, power is low: treat non-significant results as inconclusive, not as 'no effect'.")
    ab = A.ablation_table(ok, metric)
    if len(ab): st.subheader("Ablation of the full pipeline"); st.dataframe(ab.round(4))
    an = A.anova_model_x_corruption(ok, metric)
    if len(an): st.subheader("Does the effect of corruption depend on the model? (two-way ANOVA)"); st.dataframe(an.round(4))

elif page == PAGES[6]:
    st.header("Reports & downloads")
    res = ss.get("results")
    if res is None and Path("results/tables/all_results.csv").exists(): res = pd.read_csv("results/tables/all_results.csv")
    if res is None: st.info("Run an experiment first."); st.stop()
    st.download_button("Raw results (CSV)", res.to_csv(index=False), "dqil_results.csv", "text/csv")
    rep = get_profile()
    st.download_button("Diagnostics (CSV)", rep.issues_frame().to_csv(index=False), "dqil_diagnostics.csv", "text/csv")
    if st.button("Build PDF research report"):
        with tempfile.TemporaryDirectory() as tmp:
            analyze_results(res, tmp, "f1", f"{tmp}/report.pdf")
            ss["pdf"] = Path(f"{tmp}/report.pdf").read_bytes()
    if ss.get("pdf"): st.download_button("Download PDF", ss["pdf"], "dqil_report.pdf", "application/pdf")
