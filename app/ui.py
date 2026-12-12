"""Look and feel: one small stylesheet plus a few reusable HTML/markdown pieces.

Colours are semi-transparent, and charts use Streamlit's theme, so the app reads correctly in light and dark mode."""
import streamlit as st

PALETTE = {"brand": "#4F46E5", "critical": "#DC2626", "warning": "#D97706", "info": "#2563EB",
           "passed": "#16A34A", "muted": "#64748B", "missing": "#DC2626", "present": "#CBD5E1"}
SEVERITY_LABEL = {"critical": "Critical", "warning": "Warning", "info": "Info", "passed": "Passed"}
SERIES_COLORS = ["#4F46E5", "#0EA5E9", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#64748B", "#EC4899"]

CSS = """
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }
  h1, h2, h3 { letter-spacing: -0.015em; }
  h1 { font-weight: 750; }
  [data-testid="stSidebarNav"] { padding-top: .5rem; }
  [data-testid="stSidebarNavSeparator"] { margin-top: .6rem; }
  [data-testid="stMetricValue"] { font-weight: 700; }
  .dqil-badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .72rem;
                font-weight: 650; letter-spacing: .03em; text-transform: uppercase; vertical-align: middle; }
  .dqil-lead { font-size: 1.02rem; opacity: .85; margin-top: -.6rem; margin-bottom: 1.1rem; }
  .dqil-chip { display: inline-block; padding: 1px 8px; border-radius: 6px; font-size: .8rem;
               background: rgba(79,70,229,.12); color: #4F46E5; font-weight: 600; }
  .dqil-kicker { font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; opacity: .6; }
  .dqil-issue { line-height: 1.5; }
  footer { visibility: hidden; }
</style>
"""

_BADGE = {
    "critical": ("rgba(220,38,38,.14)", "#DC2626"),
    "warning": ("rgba(217,119,6,.16)", "#B45309"),
    "info": ("rgba(37,99,235,.14)", "#2563EB"),
    "passed": ("rgba(22,163,74,.15)", "#15803D"),
}


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def badge(severity: str) -> str:
    bg, fg = _BADGE.get(severity, _BADGE["info"])
    label = SEVERITY_LABEL.get(severity, severity.title())
    return f'<span class="dqil-badge" style="background:{bg};color:{fg}">{label}</span>'


def page_header(title: str, lead: str, kicker: str | None = None) -> None:
    if kicker:
        st.markdown(f'<div class="dqil-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="dqil-lead">{lead}</div>', unsafe_allow_html=True)


def empty_state(message: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{message}**")
        st.caption("Start on the **Overview** page: load a sample dataset or upload your own file.")
