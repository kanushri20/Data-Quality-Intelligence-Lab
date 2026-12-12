"""Test harness: renders ONE dashboard page with a dataset preloaded. Used by tests/test_app.py through AppTest.

Environment variables (set by the tests):
  DQIL_PAGE     name of a page function in app/views.py (required)
  DQIL_SAMPLE   sample dataset to load (default breast_cancer); DQIL_DATA=0 loads nothing
  DQIL_DIRTY    "1" injects 10% missing values, so pages have something to diagnose
  DQIL_SPECS    JSON list of corruption specs to select (as the Corruption lab would)
"""
import json
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP.parent / "src"))
sys.path.insert(0, str(APP))

import streamlit as st  # noqa: E402

import state  # noqa: E402
import views  # noqa: E402
from ui import inject_css  # noqa: E402

inject_css()
if os.environ.get("DQIL_DATA", "1") == "1" and state.get_data() is None:
    X, y = state.load_sample(os.environ.get("DQIL_SAMPLE", "breast_cancer"))
    if os.environ.get("DQIL_DIRTY") == "1":
        import numpy as np
        X = X.copy()
        rng = np.random.default_rng(0)
        for c in X.columns[:4]:
            X.loc[rng.random(len(X)) < 0.1, c] = np.nan
    state.set_data("breast_cancer", X, y, target="target", source="sample")
if os.environ.get("DQIL_SPECS"):
    st.session_state["specs"] = json.loads(os.environ["DQIL_SPECS"])

getattr(views, os.environ["DQIL_PAGE"])()
