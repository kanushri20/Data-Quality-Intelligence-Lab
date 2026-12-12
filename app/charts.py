"""Plotly figures for the dashboard. Pure functions: DataFrames in, figures out (easy to test and reuse)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ui import PALETTE, SERIES_COLORS

CRITICAL_MISSING = 0.20   # a column above this share of gaps is 'critical' (same rule as the reference dashboards)


def missing_matrix(X: pd.DataFrame, max_cols: int = 40, max_rows: int = 150, seed: int = 0) -> go.Figure:
    """Heatmap: one line per column (worst first), one cell per sampled record. Red = missing."""
    rates = X.isna().mean().sort_values(ascending=False)
    cols = [c for c in rates.index[:max_cols]]
    rows = np.sort(np.random.default_rng(seed).choice(len(X), min(max_rows, len(X)), replace=False))
    M = X.iloc[rows][cols].isna().to_numpy().T.astype(int)          # shape: columns x records
    labels = [f"{c}  {rates[c]:.0%}" + ("  ●" if rates[c] > CRITICAL_MISSING else "") for c in cols]
    hover = [[f"<b>{c}</b> · record {r}<br>{'MISSING' if M[i, j] else 'has a value'}"
              for j, r in enumerate(rows)] for i, c in enumerate(cols)]
    fig = go.Figure(go.Heatmap(
        z=M, x=[str(r) for r in rows], y=labels, text=hover, hoverinfo="text", zmin=0, zmax=1,
        colorscale=[[0, PALETTE["present"]], [0.999, PALETTE["present"]], [1, PALETTE["missing"]]],
        showscale=False, xgap=1, ygap=2))
    fig.update_layout(height=max(320, 22 * len(cols) + 110), margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(title="sampled records (dataset row numbers)", showticklabels=False)
    fig.update_yaxes(autorange="reversed")
    return fig


def nullity_correlation(X: pd.DataFrame):
    """Correlation between missingness indicators: 1 = two columns are missing together. None if fewer than 2 columns have gaps."""
    cols = [c for c in X.columns if X[c].isna().any() and not X[c].isna().all()]
    if len(cols) < 2:
        return None
    C = X[cols].isna().astype(float).corr().to_numpy()
    C = np.where(np.triu(np.ones_like(C, dtype=bool), k=1), np.nan, C)   # keep lower triangle
    text = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in C]
    fig = go.Figure(go.Heatmap(z=C, x=cols, y=cols, zmin=-1, zmax=1, colorscale="RdBu", text=text,
                               texttemplate="%{text}", hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>",
                               colorbar=dict(title="r", thickness=12)))
    size = max(360, 28 * len(cols) + 140)
    fig.update_layout(height=size, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_yaxes(autorange="reversed")
    return fig


def dimension_bars(scores: dict) -> go.Figure:
    names = list(scores.keys())
    vals = [float(scores[k]) for k in names]
    colors = [PALETTE["passed"] if v >= 0.9 else PALETTE["warning"] if v >= 0.7 else PALETTE["critical"] for v in vals]
    fig = go.Figure(go.Bar(x=vals, y=[n.replace("_", " ").title() for n in names], orientation="h", marker_color=colors,
                           text=[f"{v:.0%}" for v in vals], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", title="score (higher is better)")
    fig.update_layout(height=60 + 46 * len(names), margin=dict(l=10, r=30, t=10, b=10))
    fig.update_yaxes(autorange="reversed")
    return fig


def class_balance(y: pd.Series) -> go.Figure:
    counts = pd.Series(np.asarray(y)).value_counts().sort_index()
    fig = go.Figure(go.Bar(x=[str(i) for i in counts.index], y=counts.values, marker_color=PALETTE["brand"],
                           text=counts.values, textposition="outside", cliponaxis=False))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="class", yaxis_title="rows")
    return fig


def metric_multiples(summary: pd.DataFrame, metrics: list[str], labels: dict) -> go.Figure:
    """One small bar chart per metric; bars grouped by model and coloured by strategy. `summary` has model, strategy, metrics."""
    fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=[labels.get(m, m) for m in metrics], horizontal_spacing=0.06)
    strategies = list(dict.fromkeys(summary["strategy"]))
    for j, m in enumerate(metrics, start=1):
        for k, s in enumerate(strategies):
            d = summary[summary["strategy"] == s]
            fig.add_trace(go.Bar(x=d["model"], y=d[m], name=s, marker_color=SERIES_COLORS[k % len(SERIES_COLORS)],
                                 legendgroup=s, showlegend=(j == 1)), row=1, col=j)
    fig.update_layout(barmode="group", height=380, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.18))
    return fig


def gains_bar(gains: pd.DataFrame) -> go.Figure:
    """Mean gain of each strategy over the untreated baseline, with 95% CI (averaged over models)."""
    g = gains.groupby("strategy").agg(gain=("gain", "mean"), lo=("ci_low", "mean"), hi=("ci_high", "mean")).sort_values("gain")
    colors = [PALETTE["passed"] if v > 0 else PALETTE["critical"] for v in g["gain"]]
    fig = go.Figure(go.Bar(x=g["gain"], y=g.index, orientation="h", marker_color=colors,
                           error_x=dict(type="data", symmetric=False, array=(g["hi"] - g["gain"]).clip(lower=0),
                                        arrayminus=(g["gain"] - g["lo"]).clip(lower=0)),
                           hovertemplate="%{y}<br>gain %{x:+.4f}<extra></extra>"))
    fig.add_vline(x=0, line_width=1, line_color=PALETTE["muted"])
    fig.update_layout(height=max(300, 34 * len(g) + 90), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="mean gain over untreated baseline (bars: 95% CI)")
    return fig


def degradation_heatmap(deg: pd.DataFrame) -> go.Figure:
    pv = deg.groupby(["scenario", "model"])["degradation"].mean().unstack("model")
    text = [[f"{v:.3f}" if pd.notna(v) else "" for v in row] for row in pv.to_numpy()]
    fig = go.Figure(go.Heatmap(z=pv.to_numpy(), x=list(pv.columns), y=list(pv.index), colorscale="Reds", text=text,
                               texttemplate="%{text}", colorbar=dict(title="drop", thickness=12)))
    fig.update_layout(height=max(300, 40 * len(pv) + 120), margin=dict(l=10, r=10, t=10, b=10))
    fig.update_yaxes(autorange="reversed")
    return fig
