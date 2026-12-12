"""Data Quality Intelligence Lab: dashboard entry point.

Run locally:   streamlit run app/dashboard.py
Deploy:        see docs/DEPLOY.md
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent / "src"))   # works without `pip install -e .`
sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Data Quality Intelligence Lab", page_icon="🧪", layout="wide",
                   initial_sidebar_state="expanded")

import views  # noqa: E402
from state import clear_data, get_data  # noqa: E402
from ui import inject_css  # noqa: E402


def sidebar_card() -> None:
    data = get_data()
    with st.sidebar:
        st.divider()
        if data is None:
            st.caption("No dataset loaded. Start on the Overview page.")
            return
        st.markdown(f"**Dataset:** {data['name']}")
        st.caption(f"{len(data['X']):,} rows · {data['X'].shape[1]} features\n\n"
                   f"Target: `{data['target']}` · {data['y'].nunique()} classes")
        if st.button("Unload dataset", key="btn_unload", width="stretch"):
            clear_data()
            st.rerun()


def main() -> None:
    inject_css()
    nav = st.navigation({
        "Start": [st.Page(views.overview, title="Overview", icon=":material/dashboard:", default=True)],
        "Diagnose": [st.Page(views.missing, title="Missing values", icon=":material/grid_on:"),
                     st.Page(views.quality, title="Quality report", icon=":material/fact_check:")],
        "Experiment": [st.Page(views.corruption, title="Corruption lab", icon=":material/science:"),
                       st.Page(views.experiment, title="Run & compare", icon=":material/compare_arrows:"),
                       st.Page(views.statistics, title="Statistics", icon=":material/analytics:")],
        "Export": [st.Page(views.reports, title="Reports & downloads", icon=":material/download:")],
    })
    sidebar_card()
    nav.run()


main()
