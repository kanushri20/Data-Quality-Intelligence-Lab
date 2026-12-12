"""Session state and cached computations for the dashboard.

Rule of thumb: every expensive call (loading, profiling, corruption, experiments) goes through a
`st.cache_data` wrapper here, so re-clicking, switching pages or changing a widget never recomputes
work that has not changed. Views never touch `st.session_state` keys directly; they use these helpers.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dqil.corruption.simulator import apply_corruptions
from dqil.evaluation.runner import run_grid
from dqil.ingestion.loader import load_builtin
from dqil.ingestion.validate import read_table
from dqil.profiling.profiler import profile

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_RESULTS = ROOT / "results" / "tables" / "all_results.csv"

SAMPLE_DATASETS = {
    "breast_cancer_gaps": "Demo of a messy dataset: breast cancer with four badly damaged columns, scattered gaps and duplicates.",
    "breast_cancer": "Real Wisconsin breast-cancer measurements: 569 samples, 30 numeric features, benign vs malignant.",
    "synthetic": "Mixed numeric and categorical classification benchmark with known ground truth (about 5,000 rows).",
    "synthetic_imbalanced": "Like 'synthetic', but only about 8% of rows are in the rare class. Good for imbalance tests.",
}

_KEY = "dqil_data"          # dict: name, X, y, yc, target, source
_RESULTS = "dqil_results"  # dict: df, dataset, scenario


# ----------------------------------------------------------------- data (session)
def get_data() -> dict | None:
    return st.session_state.get(_KEY)


def set_data(name: str, X: pd.DataFrame, y: pd.Series, target: str, source: str) -> None:
    """Make a dataset current. Results and corruption settings belong to the old dataset, so they are cleared."""
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    X = X.reset_index(drop=True)
    st.session_state[_KEY] = {"name": name, "X": X, "y": y, "yc": pd.factorize(y)[0], "target": target, "source": source}
    st.session_state.pop(_RESULTS, None)
    st.session_state["specs"] = []


_NOTES = "dqil_notes"       # warnings that must survive a st.rerun() (shown once on the next page load)


def set_notes(messages) -> None:
    st.session_state[_NOTES] = list(messages)


def pop_notes() -> list[str]:
    return st.session_state.pop(_NOTES, [])


def get_specs() -> list[dict]:
    return st.session_state.get("specs", [])


def set_specs(specs: list[dict]) -> None:
    st.session_state["specs"] = specs


def clear_data() -> None:
    for key in (_KEY, _RESULTS, _NOTES, "specs", "pdf_bytes"):
        st.session_state.pop(key, None)


def set_results(df: pd.DataFrame, dataset: str, scenario: str) -> None:
    st.session_state[_RESULTS] = {"df": df, "dataset": dataset, "scenario": scenario}


def get_session_results() -> dict | None:
    """Results of the experiment run in this session (None if none has been run yet)."""
    return st.session_state.get(_RESULTS)


# ----------------------------------------------------------------- cached computations
@st.cache_data(show_spinner="Loading sample dataset...", max_entries=8)
def load_sample(name: str, max_rows: int = 5000):
    if name == "breast_cancer_gaps":                 # fixed, documented corruption of real data: reproducible demo
        base = load_builtin("breast_cancer")
        cols = list(base.X.columns)
        Xd, yd, _, _ = apply_corruptions(base.X, base.y.to_numpy(), [
            {"type": "missing", "rate": 0.28, "mechanism": "MAR", "columns": cols[:4]},   # badly damaged: critical
            {"type": "missing", "rate": 0.05, "mechanism": "MCAR", "columns": cols[4:14]},  # light scattered gaps
            {"type": "duplicates", "rate": 0.03}], seed=7)
        return pd.DataFrame(Xd), pd.Series(yd, name="target")
    ds = load_builtin(name, max_rows=max_rows)
    return ds.X, ds.y


@st.cache_data(show_spinner=False, max_entries=8)
def read_upload(content: bytes, filename: str) -> pd.DataFrame:
    return read_table(io.BytesIO(content), filename)


@st.cache_data(show_spinner="Profiling your data...", max_entries=16)
def get_profile(X: pd.DataFrame, yc: np.ndarray, target: str):
    return profile(X, yc, target_name=target)


@st.cache_data(show_spinner="Applying corruption and re-profiling...", max_entries=16)
def corrupt_and_profile(X: pd.DataFrame, yc: np.ndarray, specs_json: str, seed: int):
    specs = json.loads(specs_json)
    Xc, yc2, log, _ = apply_corruptions(X, yc, specs, int(seed))
    return Xc, yc2, log.events, profile(Xc, yc2, run_label_noise=True)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_experiment(X: pd.DataFrame, yc: np.ndarray, dataset: str, specs_json: str,
                      strategies: tuple, models: tuple, seeds: int, workers: int) -> pd.DataFrame:
    specs = json.loads(specs_json)
    scenarios = [specs] if specs else []
    return run_grid({dataset: (X, pd.Series(yc))}, scenarios, list(strategies), list(models),
                    tuple(range(seeds)), n_jobs=workers, verbose=False)


@st.cache_data(show_spinner=False)
def load_shipped_results() -> pd.DataFrame | None:
    if not SHIPPED_RESULTS.exists():
        return None
    return pd.read_csv(SHIPPED_RESULTS)


SHIPPED_TABLES = {"degradation": "degradation.csv", "gains": "remediation_gains.csv",
                  "ablation": "ablation.csv", "anova": "anova.csv"}


@st.cache_data(show_spinner=False)
def load_shipped_tables() -> dict:
    """Statistics the project already computed for its F1 study (instant, no bootstrap needed)."""
    out = {}
    for key, fname in SHIPPED_TABLES.items():
        path = ROOT / "results" / "tables" / fname
        if path.exists():
            out[key] = pd.read_csv(path)
    return out


@st.cache_data(show_spinner=False, max_entries=8)
def live_statistics(df: pd.DataFrame, metric: str):
    """Run the statistical analyses on any results table. Each analysis fails on its own, so one problem
    never blanks the page. Returns (tables, errors)."""
    from dqil.statistics import analysis as A
    tables, errors = {}, {}

    def attempt(name, fn):
        try:
            tables[name] = fn()
        except Exception as e:  # reported on the page, not raised
            errors[name] = f"{type(e).__name__}: {e}"

    if "clean" in set(df["scenario"]):
        attempt("degradation", lambda: A.degradation_table(df, metric))
    attempt("gains", lambda: A.remediation_gains(df, metric))
    attempt("ablation", lambda: A.ablation_table(df, metric))
    attempt("anova", lambda: A.anova_model_x_corruption(df, metric))
    return tables, errors


def to_display(df: pd.DataFrame) -> pd.DataFrame:
    """Make any frame safe for st.dataframe: mixed-type object columns are converted to text.

    Arrow (Streamlit's table engine) raises on columns that mix numbers and strings, which real-world
    CSVs often contain. Converting here prevents a crash on the display side only; the data is untouched."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(lambda v: None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v))
    return out
