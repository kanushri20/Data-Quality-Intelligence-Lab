from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def heatmap_degradation(deg: pd.DataFrame, path: str, metric="F1"):
    pv = deg.groupby(["scenario", "model"])["degradation"].mean().unstack("model")
    fig, ax = plt.subplots(figsize=(1.2 * pv.shape[1] + 3, 0.45 * pv.shape[0] + 2))
    im = ax.imshow(pv.to_numpy(), cmap="Reds", aspect="auto")
    ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns); ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels(pv.index)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            ax.text(j, i, f"{pv.iat[i, j]:.3f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"{metric} degradation vs clean data (baseline pipeline)"); fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def bar_gains(gains: pd.DataFrame, scenario: str, path: str, metric="F1"):
    g = gains[(gains.scenario == scenario) & ~gains.strategy.str.startswith("full-")]
    g = g.groupby("strategy").agg(gain=("gain", "mean"), lo=("ci_low", "mean"), hi=("ci_high", "mean")).sort_values("gain")
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(g) + 1.5))
    ax.barh(g.index, g["gain"], xerr=[g["gain"] - g["lo"], g["hi"] - g["gain"]], color=["#2a9d8f" if v > 0 else "#e76f51" for v in g["gain"]])
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel(f"Mean {metric} gain over untreated baseline (avg across models; bars = mean 95% CI)")
    ax.set_title(f"Remediation effectiveness: {scenario}"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def line_sensitivity(df: pd.DataFrame, corruption_type: str, path: str, metric="f1"):
    d = df[(df.status == "ok") & (df.strategy == "baseline") & ((df.corruption_type == corruption_type) | (df.scenario == "clean"))].copy()
    d["level"] = d["level"].fillna(0)
    fig, ax = plt.subplots(figsize=(6, 4))
    for md, g in d.groupby("model"):
        s = g.groupby("level")[metric].agg(["mean", "sem"]).reset_index()
        ax.errorbar(s["level"], s["mean"], yerr=1.96 * s["sem"].fillna(0), marker="o", label=md, capsize=3)
    ax.set_xlabel(f"{corruption_type} level"); ax.set_ylabel(metric); ax.legend(); ax.set_title(f"Sensitivity to {corruption_type}")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def recommender_bars(res: dict, path: str):
    names = ["no treatment", "random", "best fixed", "rule-based", "learned", "oracle"]
    vals = [0, res["random_gain"], res["best_fixed_gain"], res.get("rule_based_gain", 0), res["recommender_gain"], res["oracle_gain"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.5)); ax.bar(names, vals, color=["#999", "#bbb", "#4c78a8", "#e9c46a", "#2a9d8f", "#264653"])
    ax.set_ylabel("Mean F1 gain over baseline"); ax.set_title("Remediation selection (leave-scenario-out)")
    plt.setp(ax.get_xticklabels(), rotation=20); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
