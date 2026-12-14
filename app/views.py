"""The dashboard pages. One function per page; heavy lifting lives in state.py, charts.py and the dqil package.

Page flow:  Overview (load data) -> Missing values / Quality report -> Corruption lab -> Run & compare -> Statistics -> Reports
"""
import json
import os
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import charts
from state import (SAMPLE_DATASETS, cached_experiment, clear_data, corrupt_and_profile, get_data, get_profile,
                   get_session_results, get_specs, live_statistics, load_sample, load_shipped_results,
                   load_shipped_tables, pop_notes, read_upload, set_data, set_notes, set_results, set_specs, to_display)
from ui import badge, empty_state, page_header
from dqil.corruption.simulator import scenario_name
from dqil.ingestion.validate import MAX_UPLOAD_MB, check_dataset, check_upload, estimate_fits, stratified_subsample
from dqil.models.zoo import MODEL_LABELS, MODEL_NAMES
from dqil.profiling.profiler import SEVERITY_ORDER
from dqil.remediation.strategies import STRATEGY_LIBRARY
from dqil.reporting.pipeline import analyze_results
from dqil.statistics import analysis as A
from dqil.statistics.recommender import rule_based_choice
from dqil.reporting.report import build_pdf

STRATEGY_CHOICES = [s for s in STRATEGY_LIBRARY if s != "baseline" and not s.startswith("full-")]
DEFAULT_STRATEGIES = ["impute_knn", "outlier_clip", "label_clean", "full"]
METRIC_LABELS = {"f1": "F1", "accuracy": "Accuracy", "roc_auc": "ROC-AUC", "balanced_accuracy": "Balanced accuracy",
                 "ece": "Calibration error (ECE)"}
MAX_WORKERS = min(4, os.cpu_count() or 1)


def require_data():
    data = get_data()
    if data is None:
        empty_state("No dataset loaded yet.")
    return data


def _json(specs) -> str:
    return json.dumps(specs, sort_keys=True)


# =============================================================== Overview
def overview():
    page_header("Data Quality Intelligence Lab",
                "Load a dataset, see exactly what is wrong with it, and measure how much it hurts a model.",
                kicker="Start here")
    _load_panel()
    for msg in pop_notes():
        st.warning(msg)
    data = get_data()
    if data is None:
        return
    X, y = data["X"], data["y"]
    s = get_profile(X, data["yc"], data["target"]).summary()

    st.subheader(f"'{data['name']}' at a glance")
    c = st.columns(5)
    c[0].metric("Rows", f"{len(X):,}", border=True)
    c[1].metric("Feature columns", X.shape[1], border=True)
    c[2].metric("Missing cells", f"{X.isna().to_numpy().mean():.1%}", border=True)
    c[3].metric("Duplicate rows", f"{s['duplicate_records']:,}", border=True)
    c[4].metric("Quality score", f"{s['quality_score']:.0f} / 100", border=True)

    st.subheader("Data exploration")
    st.caption("Every column at a glance. Completeness under 100% means gaps; the bars show each column's shape "
               "(histogram for numbers, frequencies for categories).")
    st.dataframe(explorer_table(X), hide_index=True, width="stretch", column_config={
        "Column": st.column_config.TextColumn("Column", width="medium"),
        "Type": st.column_config.TextColumn("Type"),
        "Completeness": st.column_config.ProgressColumn("Completeness", min_value=0, max_value=1, format="percent"),
        "Distinct": st.column_config.NumberColumn("Distinct values", format="%d"),
        "Mean": st.column_config.NumberColumn("Mean", format="%.3f"),
        "Min": st.column_config.NumberColumn("Min", format="%.3f"),
        "Max": st.column_config.NumberColumn("Max", format="%.3f"),
        "Std": st.column_config.NumberColumn("Std dev", format="%.3f"),
        "Top value": st.column_config.TextColumn("Most common (categories)"),
        "Distribution": st.column_config.BarChartColumn("Distribution", y_min=0),
    })

    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown(f"**Class balance of `{data['target']}`**")
        st.plotly_chart(charts.class_balance(y), width="stretch")
    with c2:
        st.markdown("**Where to go next**")
        st.markdown(
            "1. **Missing values**: where the gaps are and whether they travel together.\n"
            "2. **Quality report**: a 0-100 score, each finding, and the suggested fix.\n"
            "3. **Corruption lab**: inject defects on purpose to see how fragile your model is.\n"
            "4. **Run & compare**: test which fix actually helps, on clean held-out data.\n"
            "5. **Reports**: export tables, diagnostics and a PDF.")


def _load_panel():
    with st.container(border=True):
        st.markdown("#### 1 · Choose a dataset")
        sample_tab, upload_tab = st.tabs(["Sample datasets", "Upload your own file"])
        with sample_tab:
            c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
            name = c1.selectbox("Sample dataset", list(SAMPLE_DATASETS), key="sample_name",
                                format_func=lambda k: k.replace("_", " ").title())
            c1.caption(SAMPLE_DATASETS[name])
            if c2.button("Load sample", type="primary", width="stretch", key="btn_sample"):
                X, y = load_sample(name)
                set_data(name, X, y, target="target", source="sample")
                st.toast(f"Loaded {name.replace('_', ' ')}")
                st.rerun()
        with upload_tab:
            _upload_section()


def _upload_section():
    up = st.file_uploader(f"CSV, TSV or Excel file (up to {MAX_UPLOAD_MB} MB)",
                          type=["csv", "tsv", "xlsx", "xls"], key="uploader")
    if up is None:
        st.caption("The file is read for this session only. Your original file is never modified.")
        return
    v = check_upload(up.name, up.size)
    if not v.ok:
        for msg in v.errors:
            st.error(msg)
        return
    try:
        df = read_upload(up.getvalue(), up.name)
    except ValueError as e:
        st.error(str(e))
        return
    st.caption(f"Read **{len(df):,} rows x {df.shape[1]} columns** from `{up.name}`. Preview:")
    st.dataframe(to_display(df.head(5)), hide_index=True, width="stretch")
    target = st.selectbox("Which column do you want to predict? (the target)", list(df.columns),
                          index=len(df.columns) - 1, key="target_col")
    if st.button("Use this file", type="primary", key="btn_upload"):
        has_target = df[target].notna()
        dropped = int((~has_target).sum())
        d = df[has_target].reset_index(drop=True)
        X, y = d.drop(columns=[target]), d[target]
        v = check_dataset(X, y)
        if not v.ok:
            for msg in v.errors:
                st.error(msg)
            return
        if dropped:
            v.warnings.insert(0, f"{dropped:,} row(s) with an empty target were removed.")
        set_data(up.name, X, y, target=str(target), source="upload")
        set_notes(v.warnings)            # shown after the rerun, so they are not lost
        st.toast(f"Loaded {up.name}")
        st.rerun()


def explorer_table(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in X.columns:
        col = X[c]
        is_num = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
        r = {"Column": str(c), "Type": "numeric" if is_num else "categorical",
             "Completeness": float(1 - col.isna().mean()), "Distinct": int(col.nunique(dropna=True))}
        if is_num:
            v = col.astype(float).dropna()
            if len(v):
                r.update({"Mean": v.mean(), "Min": v.min(), "Max": v.max(), "Std": v.std(),
                          "Distribution": np.histogram(v, bins=20)[0].tolist()})
            else:
                r["Distribution"] = []
        else:
            vc = col.dropna().astype(str).value_counts().head(12)
            r["Top value"] = str(vc.index[0]) if len(vc) else None
            r["Distribution"] = vc.tolist()
        rows.append(r)
    return pd.DataFrame(rows)


# =============================================================== Diagnose
def missing():
    page_header("Missing values",
                "Where the gaps are, whether they travel together, and which columns are critical (more than 20% empty).",
                kicker="Diagnose")
    data = require_data()
    if data is None:
        return
    X = data["X"]
    rates = X.isna().mean()
    gap_cols = rates[rates > 0].sort_values(ascending=False)
    c = st.columns(4)
    c[0].metric("Missing cells", f"{X.isna().to_numpy().mean():.2%}", border=True)
    c[1].metric("Columns with gaps", f"{len(gap_cols)} / {X.shape[1]}", border=True)
    c[2].metric("Critical columns (>20%)", int((rates > charts.CRITICAL_MISSING).sum()), border=True)
    c[3].metric("Records with any gap", f"{X.isna().any(axis=1).mean():.1%}", border=True)
    if gap_cols.empty:
        st.success("No missing values in this dataset. Nothing to fill in.")
        return

    st.markdown("**Missing-value heatmap**")
    st.plotly_chart(charts.missing_matrix(X), width="stretch")
    st.caption("Each line is a column (worst first), each cell a sampled record. Red = missing. ● marks critical columns.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Do the gaps travel together?**")
        fig = charts.nullity_correlation(X)
        if fig is None:
            st.info("Fewer than two columns have gaps, so there is no pattern to compare.")
        else:
            st.plotly_chart(fig, width="stretch")
            st.caption("Correlation between missingness patterns. Near 1: two columns are blank on the same records, "
                       "often a shared cause or a failed join. Near 0: independent.")
    with right:
        st.markdown("**Gaps per column**")
        table = pd.DataFrame({"Column": gap_cols.index.astype(str), "Missing": gap_cols.values})
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Missing": st.column_config.ProgressColumn("Missing", min_value=0, max_value=1, format="percent")})

    nmar = [i for i in get_profile(X, data["yc"], data["target"]).issues if i.code == "missing_not_random"]
    if nmar:
        st.warning(nmar[0].message)
    else:
        st.caption("No statistically significant link between the gaps and the target was found (chi-square test), "
                   "so simple imputation is probably safe.")


def quality():
    page_header("Quality report",
                "A 0-100 score, the dimensions behind it, and every finding with its severity.", kicker="Diagnose")
    data = require_data()
    if data is None:
        return
    rep = get_profile(data["X"], data["yc"], data["target"])
    s = rep.summary()
    sev = Counter(i.severity for i in rep.issues)
    c = st.columns(4)
    c[0].metric("Quality score", f"{s['quality_score']:.0f} / 100", border=True)
    c[1].metric("Critical", sev.get("critical", 0), border=True)
    c[2].metric("Warnings", sev.get("warning", 0), border=True)
    c[3].metric("Checks passed", sev.get("passed", 0), border=True)

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Quality dimensions**")
        st.plotly_chart(charts.dimension_bars(rep.dimension_scores), width="stretch")
    with right:
        st.markdown("**Suggested fix**")
        rec = rule_based_choice(rep.meta)
        if rec in STRATEGY_LIBRARY:
            st.info(f"**{rec}**: {STRATEGY_LIBRARY[rec].description}")
            st.caption("Test it against the untreated baseline in Run & compare.")
        else:
            st.success("No fix suggested: no defect crossed its threshold.")
        st.caption("Rules use thresholds fixed in advance (docs/methodology.md), not tuned on results.")

    st.markdown("**Findings**")
    for issue in sorted(rep.issues, key=lambda i: SEVERITY_ORDER.get(i.severity, 9)):
        with st.container(border=True):
            st.markdown(f"{badge(issue.severity)}&nbsp;&nbsp;{issue.message}", unsafe_allow_html=True)
    with st.expander("Column-level statistics"):
        st.dataframe(to_display(rep.column_stats), hide_index=True, width="stretch")


# =============================================================== Experiment
DEFECTS = {
    "missing": ("Missing values", "Blank out a share of cells."),
    "label_noise": ("Label noise", "Flip a share of the training labels."),
    "duplicates": ("Duplicate records", "Copy a share of rows."),
    "outliers": ("Outliers", "Push some numeric cells far from the mean."),
    "category_noise": ("Category noise", "Mis-spell categories (case, spaces, underscores)."),
    "leakage": ("Target leakage", "Add a feature that secretly reveals the label."),
}


def corruption():
    page_header("Corruption lab",
                "Inject controlled defects into a copy of your data, then see what they do to quality. "
                "Your original is never changed.", kicker="Experiment")
    data = require_data()
    if data is None:
        return
    X, yc = data["X"], data["yc"]
    st.markdown("**Choose the defects to inject** (tick one or more)")
    specs = []
    cols = st.columns(3)
    with cols[0]:
        with st.container(border=True):
            st.markdown(f"**{DEFECTS['missing'][0]}**")
            if st.checkbox("Add missing values", key="c_missing"):
                rate = st.slider("Share of cells blanked", 0.01, 0.5, 0.10, 0.01, key="s_missing")
                mech = st.selectbox("Mechanism", ["MCAR", "MAR"], key="m_missing",
                                    help="MCAR: gaps appear at random. MAR: gaps depend on another column, like real survey data.")
                specs.append({"type": "missing", "rate": rate, "mechanism": mech})
    with cols[1]:
        with st.container(border=True):
            st.markdown(f"**{DEFECTS['label_noise'][0]}**")
            if st.checkbox("Add label noise", key="c_label"):
                rate = st.slider("Share of labels flipped", 0.01, 0.4, 0.10, 0.01, key="s_label")
                specs.append({"type": "label_noise", "rate": rate})
    with cols[2]:
        with st.container(border=True):
            st.markdown(f"**{DEFECTS['duplicates'][0]}**")
            if st.checkbox("Add duplicate records", key="c_dup"):
                rate = st.slider("Share of rows duplicated", 0.01, 0.5, 0.15, 0.01, key="s_dup")
                specs.append({"type": "duplicates", "rate": rate})
    cols = st.columns(3)
    with cols[0]:
        with st.container(border=True):
            st.markdown(f"**{DEFECTS['outliers'][0]}**")
            if st.checkbox("Add outliers", key="c_out"):
                rate = st.slider("Share of numeric cells", 0.005, 0.1, 0.02, 0.005, key="s_out")
                mag = st.slider("Size (standard deviations)", 3, 20, 8, key="m_out")
                specs.append({"type": "outliers", "rate": rate, "magnitude": float(mag)})
    with cols[1]:
        with st.container(border=True):
            st.markdown(f"**{DEFECTS['category_noise'][0]}**")
            if st.checkbox("Add category noise", key="c_cat"):
                rate = st.slider("Share of categorical cells", 0.05, 0.6, 0.20, 0.01, key="s_cat")
                specs.append({"type": "category_noise", "rate": rate})
    with cols[2]:
        with st.container(border=True):
            st.markdown(f"**{DEFECTS['leakage'][0]}**")
            if st.checkbox("Add target leakage", key="c_leak"):
                strength = st.slider("How often it reveals the label", 0.6, 1.0, 0.97, 0.01, key="s_leak")
                specs.append({"type": "leakage", "strength": strength})

    seed = st.number_input("Random seed", 0, 9999, 0, key="seed",
                           help="Same seed + same settings = exactly the same corrupted data.")
    set_specs(specs)
    if not specs:
        st.info("Tick at least one defect above to see its effect. The Run & compare page uses the scenario you set here.")
        return

    st.success(f"Scenario **{scenario_name(specs)}** is ready. It will be used in Run & compare.")
    _, _, events, rep2 = corrupt_and_profile(X, yc, _json(specs), int(seed))
    base = get_profile(X, yc, data["target"]).summary()
    after = rep2.summary()

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Before vs after**")
        comp = pd.DataFrame({"Original": base, "Corrupted": after})
        st.dataframe(comp, width="stretch")
    with right:
        st.markdown("**What was changed**")
        log = pd.DataFrame(events).dropna(axis=1, how="all")
        st.dataframe(to_display(log), hide_index=True, width="stretch")
    st.markdown("**Issues detected in the corrupted copy**")
    st.dataframe(to_display(rep2.issues_frame()), hide_index=True, width="stretch")


def experiment():
    page_header("Run & compare",
                "Train models on corrupted training data, apply each fix, and measure which one actually helps "
                "on clean held-out data.", kicker="Experiment")
    data = require_data()
    if data is None:
        return
    specs = get_specs()
    label = scenario_name(specs) if specs else "clean (no corruption)"
    st.info(f"Scenario: **{label}**. Change it in the Corruption lab. Corruption touches the training split only; "
            "scores are always measured on clean test data.")

    c = st.columns([2, 2, 1])
    strategies = c[0].multiselect("Remediation strategies", STRATEGY_CHOICES, default=DEFAULT_STRATEGIES,
                                  format_func=lambda k: k.replace("_", " "), key="exp_strategies",
                                  help="Each is compared with doing nothing (the untreated baseline).")
    models = c[1].multiselect("Models", MODEL_NAMES, default=["logreg", "rf", "xgb"],
                              format_func=lambda k: MODEL_LABELS.get(k, k), key="exp_models")
    seeds = int(c[2].number_input("Repeats", 2, 10, 3, key="exp_seeds",
                                  help="Independent random splits. More repeats = more reliable, but slower."))
    c2 = st.columns([2, 2])
    max_rows = c2[0].select_slider("Rows used (random, class-preserving sample)", [500, 1000, 1500, 2500, 5000],
                                   value=1500, key="exp_rows", help="Smaller is faster. Every class is always kept.")
    with c2[1].expander("Advanced"):
        workers = st.slider("Parallel workers", 1, max(MAX_WORKERS, 1), 1, key="exp_workers",
                            help="More workers = faster on multi-core machines. 1 is safest.")

    if not models:
        st.error("Pick at least one model.")
    if not strategies:
        st.warning("Pick at least one strategy to compare against the untreated baseline.")
    fits = estimate_fits(len(strategies), len(models), seeds, 1 if specs else 0, include_clean=True)
    st.caption(f"This run will fit about **{fits:,} models**. Identical settings are cached, so repeats are instant.")

    if st.button("Run experiment", type="primary", disabled=not (models and strategies), key="btn_run"):
        Xs, ys = stratified_subsample(data["X"], data["yc"], int(max_rows), seed=0)
        t0 = time.perf_counter()
        try:
            with st.spinner(f"Fitting {fits:,} models on {len(Xs):,} rows..."):
                df = cached_experiment(Xs, ys.to_numpy(), data["name"], _json(specs), tuple(strategies),
                                       tuple(models), seeds, int(workers))
        except Exception as e:  # keep the app alive and explain; the cause is shown, not a traceback
            st.error(f"The experiment could not finish: {e}. Try fewer models, fewer repeats or fewer rows.")
            return
        set_results(df, data["name"], label)
        st.toast(f"Finished in {time.perf_counter() - t0:.0f} s")

    sess = get_session_results()
    if sess is None:
        st.info("No experiment has been run in this session yet. Choose your options and press **Run experiment**.")
        return
    _show_results(sess)


def _show_results(sess: dict):
    df = sess["df"]
    ok = A.ok(df)
    failed = df[df["status"] != "ok"]
    st.caption(f"Results for **{sess['dataset']}**, scenario **{sess['scenario']}**: {len(ok):,} successful fits.")
    if len(failed):
        st.warning(f"{len(failed):,} fit(s) failed and are excluded from the statistics.")
        with st.expander("Show failed fits"):
            st.dataframe(to_display(failed.groupby(["strategy", "model", "status"]).size().reset_index(name="count")),
                         hide_index=True, width="stretch")
    if ok.empty:
        st.error("No fit succeeded. Check the failed fits above.")
        return

    corrupted = ok[ok["scenario"] != "clean"]
    view = corrupted if len(corrupted) else ok
    tab_gain, tab_bench = st.tabs(["Remediation gains", "Model benchmark"])
    with tab_gain:
        gains = A.remediation_gains(view, "f1")
        if gains.empty:
            st.info("Select at least one remediation strategy to see gains.")
        else:
            avg = gains.groupby("strategy")["gain"].mean().sort_values(ascending=False)
            if avg.iloc[0] > 0:
                st.success(f"Best average gain: **{avg.index[0]}** (+{avg.iloc[0]:.3f} F1 over doing nothing, "
                           "averaged over models).")
            else:
                st.warning("No strategy beat the untreated baseline on average here. Aggressive cleaning is not free.")
            left, right = st.columns([3, 2])
            with left:
                st.plotly_chart(charts.gains_bar(gains), width="stretch")
            with right:
                table = gains[["model", "strategy", "gain", "p_holm"]].sort_values("gain", ascending=False)
                st.dataframe(table.round(4), hide_index=True, width="stretch", column_config={
                    "model": st.column_config.TextColumn("Model"), "strategy": st.column_config.TextColumn("Strategy"),
                    "gain": st.column_config.NumberColumn("F1 gain", format="%+.4f"),
                    "p_holm": st.column_config.NumberColumn("p (Holm)", format="%.3f")})
            st.caption("Gain = paired difference in F1 versus the untreated baseline, same split and model. "
                       "With few repeats the statistics are weak: treat small gains as inconclusive.")
    with tab_bench:
        metrics = ["f1", "roc_auc", "accuracy", "ece"]
        summ = view.groupby(["model", "strategy"])[metrics].mean().reset_index()
        summ["model"] = summ["model"].map(lambda m: MODEL_LABELS.get(m, m))
        labels = {"f1": "F1 (higher is better)", "roc_auc": "ROC-AUC (higher)", "accuracy": "Accuracy (higher)",
                  "ece": "Calibration error (lower)"}
        st.plotly_chart(charts.metric_multiples(summ, metrics, labels), width="stretch")
        bench = ok.groupby(["scenario", "model", "strategy"])[["accuracy", "f1", "roc_auc", "ece", "train_time"]].mean().reset_index()
        st.dataframe(bench.round(4), hide_index=True, width="stretch", column_config={
            "train_time": st.column_config.NumberColumn("Train time (s)", format="%.3f")})


# =============================================================== Analyse
def statistics():
    page_header("Statistics",
                "Are the differences real? Paired tests, bootstrap confidence intervals and multiple-comparison correction.",
                kicker="Analyse")
    sources = {}
    sess = get_session_results()
    if sess is not None:
        sources["This session's experiment"] = sess["df"]
    shipped = load_shipped_results()
    if shipped is not None:
        sources["Shipped study (reduced run)"] = shipped
    sources["Upload a results CSV"] = None
    choice = st.radio("Results to analyse", list(sources), horizontal=True, key="stats_source")

    df = sources[choice]
    if df is None:
        up = st.file_uploader("Results CSV (e.g. results/tables/all_results.csv)", type=["csv"], key="stats_upload")
        if up is None:
            st.info("Upload a results file, or choose another source above.")
            return
        try:
            df = pd.read_csv(up)
        except Exception as e:
            st.error(f"Could not read this file: {e}")
            return
    required = {"dataset", "scenario", "strategy", "model", "seed", "status", "f1"}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols:
        st.error(f"This file is missing column(s): {', '.join(missing_cols)}. Use a results file made by this dashboard "
                 "or by experiments/run_experiments.py.")
        return
    ok = A.ok(df)
    if ok.empty:
        st.error("This file contains no successful fits.")
        return

    metric_opts = [m for m in METRIC_LABELS if m in ok.columns]
    metric = st.selectbox("Metric", metric_opts, format_func=lambda m: METRIC_LABELS[m], key="stats_metric")

    if choice.startswith("Shipped") and metric == "f1" and load_shipped_tables():
        st.caption("Precomputed with the project's F1 study, so this loads instantly.")
        tables, errors = load_shipped_tables(), {}
    else:
        with st.spinner("Computing statistics (bootstrap confidence intervals, ANOVA)..."):
            tables, errors = live_statistics(ok, metric)
    _show_statistics(tables, errors)


def _show_statistics(tables: dict, errors: dict):
    for name, message in errors.items():
        st.warning(f"Could not compute the {name} analysis for this file: {message}")

    if "degradation" in tables:
        st.subheader("How much does each defect hurt?")
        st.caption("Drop = clean score minus corrupted score, using the untreated pipeline. 95% bootstrap CI; p is Holm-corrected.")
        deg = tables["degradation"]
        if deg.empty:
            st.info("Not enough paired clean and corrupted runs to estimate degradation.")
        else:
            left, right = st.columns([2, 3])
            with left:
                st.plotly_chart(charts.degradation_heatmap(deg), width="stretch")
            with right:
                st.dataframe(deg.round(4), hide_index=True, width="stretch")

    if "gains" in tables:
        st.subheader("Does each fix help?")
        gains = tables["gains"]
        if gains.empty:
            st.info("No remediation strategies in this file to compare.")
        else:
            st.dataframe(gains.round(4), hide_index=True, width="stretch")
            st.caption("With few repeats, power is low: a non-significant result is inconclusive, not proof of no effect.")

    ab = tables.get("ablation")
    if ab is not None and len(ab):
        st.subheader("Which part of the full pipeline matters?")
        st.caption("Contribution > 0 means removing that component makes the full pipeline worse.")
        st.dataframe(ab.round(4), hide_index=True, width="stretch")

    an = tables.get("anova")
    if an is not None and len(an):
        st.subheader("Does the damage depend on the model?")
        st.caption("Two-way ANOVA on degradation. A significant model x scenario row means different models suffer differently.")
        st.dataframe(an.round(4), hide_index=True, width="stretch")


# =============================================================== Export

def dataset_sections(data: dict) -> list[dict]:
    """PDF sections describing the loaded dataset's data quality (works for uploads and samples)."""
    rep = get_profile(data["X"], data["yc"], data["target"])
    s = rep.summary()
    dims = pd.DataFrame({"dimension": list(rep.dimension_scores.keys()),
                         "score": [round(float(v), 3) for v in rep.dimension_scores.values()]})
    issues = rep.issues_frame()
    sections = [{
        "heading": f"0. Dataset diagnostics: {data['name']}",
        "text": (f"{s['records']:,} rows, {s['features']} feature columns, {s['missing_pct']:.2f}% missing cells, "
                 f"{s['duplicate_records']:,} duplicate rows. Quality score {s['quality_score']:.0f}/100. "
                 f"Target column: {data['target']}."),
        "table": dims,
    }]
    if len(issues):
        sections.append({"heading": "0b. Findings", "table": issues[["severity", "message"]]})
    sections.append({"heading": "0c. Column statistics", "table": rep.column_stats})
    return sections

def reports():
    page_header("Reports & downloads", "Export tables, diagnostics and a full PDF report built from your results.",
                kicker="Export")
    data = get_data()
    sess = get_session_results()
    shipped = load_shipped_results()
    results_df = sess["df"] if sess is not None else shipped
    stem = data["name"] if data is not None else "dqil"

    c = st.columns(3)
    with c[0]:
        with st.container(border=True):
            st.markdown("**Diagnostics**")
            if data is None:
                st.caption("Load a dataset first.")
            else:
                rep = get_profile(data["X"], data["yc"], data["target"])
                st.download_button("Download diagnostics (CSV)", rep.issues_frame().to_csv(index=False),
                                   file_name=f"{stem}_diagnostics.csv", mime="text/csv", key="dl_diag")
    with c[1]:
        with st.container(border=True):
            st.markdown("**Raw results**")
            if results_df is None:
                st.caption("Run an experiment first.")
            else:
                st.download_button("Download results (CSV)", results_df.to_csv(index=False),
                                   file_name=f"{stem}_results.csv", mime="text/csv", key="dl_results")
                st.caption("Source: " + ("this session" if sess is not None else "shipped study"))
    with c[2]:
        with st.container(border=True):
            st.markdown("**PDF report**")
            if data is None and results_df is None:
                st.caption("Load a dataset or run an experiment first.")
            elif st.button("Build PDF report", key="btn_pdf"):
                with st.spinner("Building the PDF..."):
                    try:
                        with tempfile.TemporaryDirectory() as tmp:
                            path = f"{tmp}/report.pdf"
                            if results_df is None:
                                # Dataset only: no experiment has been run yet
                                build_pdf(path, f"Data quality report: {stem}", dataset_sections(data))
                            else:
                                # Dataset diagnostics first, then the experiment results
                                extra = dataset_sections(data) if data is not None else None
                                title = f"Data quality report: {stem}" if data is not None else "DQIL experimental report"
                                analyze_results(results_df, tmp, "f1", path, title=title, extra_sections=extra)
                            st.session_state["pdf_bytes"] = Path(path).read_bytes()
                    except Exception as e:
                        st.session_state.pop("pdf_bytes", None)
                        st.error(f"Could not build the report: {e}")
                st.caption("Contents: " + ("dataset diagnostics + " if data is not None else "")
                           + ("experiment results (" + ("this session" if sess is not None else "shipped study") + ")"
                              if results_df is not None else "no experiment results yet"))
            if st.session_state.get("pdf_bytes"):
                st.download_button("Download PDF", st.session_state["pdf_bytes"], file_name=f"{stem}_report.pdf",
                                   mime="application/pdf", key="dl_pdf")
    st.divider()
    if st.button("Clear the loaded dataset and results", key="btn_reset"):
        clear_data()
        st.rerun()
