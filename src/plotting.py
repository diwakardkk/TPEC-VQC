"""Publication-quality plotting for aggregate TPEC-VQC outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import collect_metrics
from .config import project_path
from .data import load_dataset


METHOD_LABELS = {
    "none": "None",
    "loss_patience": "Loss patience",
    "low_gradient": "Low gradient",
    "matched_random": "Matched random",
    "tpec": "TPEC-VQC",
}
METHOD_ORDER = ["none", "loss_patience", "low_gradient", "tpec", "matched_random"]
COLORS = {
    "none": "#4d4d4d",
    "loss_patience": "#377eb8",
    "low_gradient": "#4daf4a",
    "tpec": "#984ea3",
    "matched_random": "#ff7f00",
}
MARKERS = {"none": "o", "loss_patience": "s", "low_gradient": "^", "tpec": "D", "matched_random": "v"}


def set_plot_defaults(cfg: dict[str, Any]) -> None:
    """Set central matplotlib defaults."""
    p = cfg["plots"]
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": p["dpi"],
            "font.size": p["font_size"],
            "axes.labelsize": p["label_size"],
            "axes.titlesize": p["title_size"],
            "legend.fontsize": p["legend_size"],
            "lines.linewidth": p["line_width"],
            "lines.markersize": p["marker_size"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, stem: str, cfg: dict[str, Any]) -> None:
    out = project_path("outputs", "combined", "figures")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=cfg["plots"]["dpi"], bbox_inches="tight", facecolor="white")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_dataset_overview(cfg: dict[str, Any]) -> str:
    """Figure 1: dataset geometry."""
    fig, axes = plt.subplots(1, 2, figsize=(cfg["plots"]["figure_width_double"], 3.1), constrained_layout=True)
    for ax, dataset, title in zip(axes, ["make_circles", "iris"], ["make_circles", "Binary Iris"]):
        x, y, features, _ = load_dataset(dataset, cfg, force=False)
        for label, marker in [(0, "o"), (1, "^")]:
            mask = y == label
            ax.scatter(x[mask, 0], x[mask, 1], marker=marker, s=18, facecolors="none", edgecolors="black", label=f"class {label}")
        ax.set_xlabel(features[0])
        ax.set_ylabel(features[1])
        ax.set_title(title)
        ax.text(-0.12, 1.04, "(a)" if dataset == "make_circles" else "(b)", transform=ax.transAxes, fontweight="bold")
    axes[1].legend(frameon=False, loc="best")
    _save(fig, "figure_01_dataset_overview", cfg)
    return "Figure 1 shows the two binary datasets used in the experiments."


def _history_paths(method: str = "tpec") -> list[Path]:
    return list(project_path("outputs").glob(f"*/runs/depth_*/seed_*/{method}/history.csv"))


def figure_representative_tpec(cfg: dict[str, Any]) -> str:
    """Figure 2: deterministic representative TPEC depth-5 trajectory."""
    metrics = collect_metrics()
    tpec = metrics[(metrics["method"] == "tpec") & (metrics["depth"] == 5)].copy() if len(metrics) else pd.DataFrame()
    if tpec.empty:
        return "Figure 2 was not generated because no completed depth-5 TPEC runs were available."
    median = tpec["best_validation_balanced_accuracy"].median()
    pick = tpec.iloc[(tpec["best_validation_balanced_accuracy"] - median).abs().argsort().iloc[0]]
    hist_path = project_path("outputs", pick["dataset"], "runs", f"depth_{int(pick['depth'])}", f"seed_{int(pick['seed'])}", "tpec", "history.csv")
    events_path = hist_path.parent / "stagnation_events.csv"
    history = pd.read_csv(hist_path)
    events = pd.read_csv(events_path)
    fig, axes = plt.subplots(4, 1, figsize=(cfg["plots"]["figure_width_double"], 6.4), sharex=True, constrained_layout=True)
    series = [
        ("train_loss", "Training loss", False),
        ("gradient_norm", "Gradient norm", True),
        ("rho_detrended", "Detrended rho1", False),
        ("current_shots", "Shots", False),
    ]
    warning_epochs = history.loc[history["warning_emitted"].astype(bool), "epoch"].to_numpy()
    intervals = []
    if (hist_path.parent / "metrics.json").exists():
        import json

        intervals = json.loads((hist_path.parent / "metrics.json").read_text(encoding="utf-8"))["resource_metrics"].get("intervention_intervals", [])
    event_epochs = events.loc[events["stagnation_event"].astype(bool), "epoch"].to_numpy()
    for i, (col, ylabel, log_scale) in enumerate(series):
        ax = axes[i]
        ax.plot(history["epoch"], history[col], color="black")
        if log_scale:
            ax.set_yscale("log")
        for w in warning_epochs:
            ax.axvline(w, color=COLORS["tpec"], linestyle="--", alpha=0.8)
        for start, end in intervals:
            ax.axvspan(start, end, color=COLORS["matched_random"], alpha=0.15)
        if len(event_epochs):
            ax.axvspan(event_epochs[0], min(event_epochs[0] + cfg["stagnation"]["future_horizon"], history["epoch"].max()), color="#999999", alpha=0.12)
        ax.set_ylabel(ylabel)
        ax.text(-0.08, 1.02, f"({chr(97+i)})", transform=ax.transAxes, fontweight="bold")
    axes[-1].set_xlabel("Epoch")
    _save(fig, "figure_02_representative_tpec_trajectory", cfg)
    return "Figure 2 shows the deterministic median-proximity depth-5 TPEC trajectory."


def figure_warning_quality(cfg: dict[str, Any]) -> str:
    """Figure 3: warning precision/recall/F1."""
    metrics = collect_metrics()
    if metrics.empty:
        return "Figure 3 was not generated because no completed runs were available."
    df = metrics[metrics["method"].isin(["loss_patience", "low_gradient", "tpec"])].copy()
    rows = []
    for method in ["loss_patience", "low_gradient", "tpec"]:
        sub = df[df["method"] == method]
        for metric in ["warning_precision", "warning_recall", "warning_f1"]:
            vals = sub[metric].dropna().to_numpy(float)
            rows.append({"method": method, "metric": metric, "mean": np.nanmean(vals) if len(vals) else np.nan, "sem": np.nanstd(vals) / np.sqrt(len(vals)) if len(vals) else np.nan})
    summary = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(cfg["plots"]["figure_width_double"], 3.2), constrained_layout=True)
    x = np.arange(3)
    width = 0.24
    for i, metric in enumerate(["warning_precision", "warning_recall", "warning_f1"]):
        sub = summary[summary["metric"] == metric]
        ax.bar(x + (i - 1) * width, sub["mean"], width, yerr=sub["sem"], color=["#377eb8", "#4daf4a", "#984ea3"], edgecolor="black", linewidth=0.5, label=metric.replace("warning_", "").upper())
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in ["loss_patience", "low_gradient", "tpec"]])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _save(fig, "figure_03_warning_quality", cfg)
    return "Figure 3 compares warning precision, recall and F1 for warning-based methods."


def figure_test_balanced_accuracy(cfg: dict[str, Any]) -> str:
    """Figure 4: paired seed-level test balanced accuracy."""
    df = collect_metrics()
    if df.empty:
        return "Figure 4 was not generated because no completed runs were available."
    groups = list(df.groupby(["dataset", "depth"], observed=True))
    fig, axes = plt.subplots(len(groups), 1, figsize=(cfg["plots"]["figure_width_double"], max(3.0, 1.8 * len(groups))), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(METHOD_ORDER))
    for ax, ((dataset, depth), sub) in zip(axes, groups):
        for seed, seed_df in sub.groupby("seed"):
            vals = [seed_df.loc[seed_df["method"] == m, "test_balanced_accuracy"].mean() for m in METHOD_ORDER]
            ax.plot(x, vals, color="#bdbdbd", marker="o", linewidth=0.8, alpha=0.8)
        means = [sub.loc[sub["method"] == m, "test_balanced_accuracy"].mean() for m in METHOD_ORDER]
        ax.plot(x, means, color="black", marker="D", linewidth=1.4)
        ax.set_ylabel(f"{dataset}\ndepth {depth}")
        ax.set_ylim(0, 1.05)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER], rotation=20, ha="right")
    axes[-1].set_xlabel("Method")
    _save(fig, "figure_04_test_balanced_accuracy", cfg)
    return "Figure 4 shows paired seed-level test balanced accuracy across methods."


def figure_resource_tradeoff(cfg: dict[str, Any]) -> str:
    """Figure 5: cumulative shots versus test balanced accuracy."""
    df = collect_metrics()
    if df.empty:
        return "Figure 5 was not generated because no completed runs were available."
    fig, ax = plt.subplots(figsize=(cfg["plots"]["figure_width_double"], 3.5), constrained_layout=True)
    for method in METHOD_ORDER:
        sub = df[df["method"] == method]
        if sub.empty:
            continue
        ax.scatter(sub["cumulative_shots"], sub["test_balanced_accuracy"], marker=MARKERS[method], color=COLORS[method], edgecolor="black", linewidth=0.4, alpha=0.75, label=METHOD_LABELS[method])
        ax.scatter(sub["cumulative_shots"].mean(), sub["test_balanced_accuracy"].mean(), marker=MARKERS[method], s=90, color=COLORS[method], edgecolor="black", linewidth=1.0)
    ax.set_xlabel("Cumulative shots")
    ax.set_ylabel("Test balanced accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    _save(fig, "figure_05_resource_performance_tradeoff", cfg)
    return "Figure 5 shows seed-level and mean resource-performance trade-offs."


def figure_raw_vs_detrended(cfg: dict[str, Any]) -> str:
    """Figure 6: raw versus detrended offline autocorrelation ablation."""
    table_path = project_path("outputs", "combined", "tables", "table_05_autocorrelation_ablation.csv")
    if not table_path.exists():
        return "Figure 6 was not generated because Table 5 was unavailable."
    df = pd.read_csv(table_path)
    if df.empty:
        return "Figure 6 was not generated because Table 5 was empty."
    metrics = ["false_positive_rate", "warning_precision", "warning_recall", "median_lead_time"]
    fig, axes = plt.subplots(1, 4, figsize=(cfg["plots"]["figure_width_double"], 2.7), constrained_layout=True)
    for ax, metric in zip(axes, metrics):
        ax.bar(df["autocorrelation"], df[metric], color=["#bdbdbd", "#984ea3"], edgecolor="black", linewidth=0.5)
        ax.set_title(metric.replace("_", " "))
        ax.tick_params(axis="x", rotation=35)
    _save(fig, "figure_06_raw_vs_detrended_autocorrelation", cfg)
    return "Figure 6 compares raw and detrended autocorrelation offline warning diagnostics."


def write_all_figures(cfg: dict[str, Any]) -> list[str]:
    """Generate up to six final figures and caption text."""
    set_plot_defaults(cfg)
    captions = [
        figure_dataset_overview(cfg),
        figure_representative_tpec(cfg),
        figure_warning_quality(cfg),
        figure_test_balanced_accuracy(cfg),
        figure_resource_tradeoff(cfg),
        figure_raw_vs_detrended(cfg),
    ]
    out = project_path("outputs", "combined", "figures")
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure_captions.txt").write_text("\n".join(captions) + "\n", encoding="utf-8")
    return captions

