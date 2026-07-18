"""Aggregate result tables and statistical comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import project_path
from .data import load_dataset, split_indices
from .utils import read_json, save_table


METHOD_ORDER = ["none", "loss_patience", "low_gradient", "tpec", "matched_random"]


def collect_metrics() -> pd.DataFrame:
    """Read completed run metrics into a flat DataFrame."""
    rows = []
    for path in project_path("outputs").glob("*/runs/depth_*/seed_*/*/metrics.json"):
        metrics = read_json(path)
        if metrics.get("status") != "completed":
            continue
        test = metrics.get("test_metrics", {})
        val = metrics.get("validation_metrics", {})
        warn = metrics.get("warning_metrics", {})
        res = metrics.get("resource_metrics", {})
        rows.append(
            {
                "dataset": metrics["dataset"],
                "depth": int(metrics["depth"]),
                "seed": int(metrics["seed"]),
                "method": metrics["method"],
                "best_validation_epoch": metrics["best_validation_epoch"],
                "best_validation_balanced_accuracy": val.get("balanced_accuracy"),
                "test_balanced_accuracy": test.get("balanced_accuracy"),
                "test_accuracy": test.get("accuracy"),
                "test_f1": test.get("f1"),
                "test_roc_auc": test.get("roc_auc"),
                "warning_precision": warn.get("warning_precision"),
                "warning_recall": warn.get("warning_recall"),
                "warning_f1": warn.get("warning_f1"),
                "median_lead_time": warn.get("lead_time_median"),
                "false_warnings": warn.get("false_warnings", 0),
                "number_of_warnings": warn.get("number_of_warnings", 0),
                "number_of_stagnation_events": warn.get("number_of_stagnation_events", 0),
                "number_of_interventions": res.get("number_of_interventions", 0),
                "additional_shots": res.get("additional_shots", 0),
                "cumulative_shots": res.get("cumulative_shots", 0),
                "estimated_circuit_executions": res.get("estimated_circuit_executions", 0),
                "runtime": metrics.get("total_training_time"),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["method"] = pd.Categorical(df["method"], METHOD_ORDER, ordered=True)
    return df.sort_values(["dataset", "depth", "seed", "method"]).reset_index(drop=True)


def dataset_summary(cfg: dict[str, Any]) -> pd.DataFrame:
    """Create Table 1 dataset and split summary."""
    rows = []
    first_seed = cfg["split"]["seeds"][0]
    for dataset in ["make_circles", "iris"]:
        x, y, features, _ = load_dataset(dataset, cfg, force=False)
        splits = split_indices(dataset, y, first_seed, cfg)
        counts = pd.Series(y).value_counts().to_dict()
        rows.append(
            {
                "dataset": dataset,
                "total_samples": len(y),
                "training_samples": len(splits["train_idx"]),
                "validation_samples": len(splits["validation_idx"]),
                "test_samples": len(splits["test_idx"]),
                "features": ", ".join(features),
                "class_0_count": counts.get(0, 0),
                "class_1_count": counts.get(1, 0),
            }
        )
    return pd.DataFrame(rows)


def table_main_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Create Table 2 main classification summary."""
    metrics = [
        "test_balanced_accuracy",
        "test_accuracy",
        "test_f1",
        "test_roc_auc",
        "best_validation_balanced_accuracy",
        "cumulative_shots",
        "estimated_circuit_executions",
        "runtime",
    ]
    grouped = df.groupby(["dataset", "depth", "method"], observed=True)[metrics].agg(["mean", "std"]).reset_index()
    grouped.columns = ["_".join(c).rstrip("_") for c in grouped.columns.to_flat_index()]
    return grouped


def table_warning_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Create Table 3 warning and intervention performance."""
    grouped = df.groupby(["dataset", "depth", "method"], observed=True).agg(
        warning_precision=("warning_precision", "mean"),
        warning_recall=("warning_recall", "mean"),
        warning_f1=("warning_f1", "mean"),
        median_lead_time=("median_lead_time", "median"),
        false_warnings_per_run=("false_warnings", "mean"),
        number_of_warnings=("number_of_warnings", "sum"),
        number_of_stagnation_events=("number_of_stagnation_events", "sum"),
        number_of_interventions=("number_of_interventions", "sum"),
        additional_shots=("additional_shots", "sum"),
    ).reset_index()
    grouped["additional_shots_per_intervention"] = grouped["additional_shots"] / grouped["number_of_interventions"].replace(0, np.nan)
    return grouped


def _bootstrap_ci(values: np.ndarray, resamples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan, np.nan
    means = [np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(resamples)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _holm(p_values: list[float]) -> list[float]:
    arr = np.asarray([1.0 if not np.isfinite(p) else p for p in p_values])
    order = np.argsort(arr)
    adjusted = np.empty_like(arr)
    running = 0.0
    m = len(arr)
    for rank, idx in enumerate(order):
        val = min((m - rank) * arr[idx], 1.0)
        running = max(running, val)
        adjusted[idx] = running
    return adjusted.tolist()


def table_paired_comparisons(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Create Table 4 paired TPEC comparisons."""
    rows = []
    metrics = ["test_balanced_accuracy", "best_validation_balanced_accuracy", "cumulative_shots", "warning_f1"]
    baselines = ["none", "loss_patience", "low_gradient", "matched_random"]
    for metric in metrics:
        pivot = df.pivot_table(index=["dataset", "depth", "seed"], columns="method", values=metric, observed=True)
        for baseline in baselines:
            if "tpec" not in pivot or baseline not in pivot:
                continue
            diffs = (pivot["tpec"] - pivot[baseline]).dropna().to_numpy(float)
            ci_low, ci_high = _bootstrap_ci(diffs, cfg["statistics"]["bootstrap_resamples"], cfg["statistics"]["bootstrap_seed"])
            if len(diffs) > 0 and not np.allclose(diffs, 0):
                try:
                    stat, p = wilcoxon(diffs)
                except ValueError:
                    stat, p = np.nan, np.nan
            else:
                stat, p = np.nan, np.nan
            pos = np.sum(diffs > 0)
            neg = np.sum(diffs < 0)
            effect = (pos - neg) / (pos + neg) if pos + neg > 0 else np.nan
            rows.append(
                {
                    "metric": metric,
                    "comparison_method": baseline,
                    "n_pairs": len(diffs),
                    "mean_difference": float(np.mean(diffs)) if len(diffs) else np.nan,
                    "median_difference": float(np.median(diffs)) if len(diffs) else np.nan,
                    "ci_lower": ci_low,
                    "ci_upper": ci_high,
                    "wilcoxon_statistic": stat,
                    "raw_p_value": p,
                    "holm_adjusted_p_value": np.nan,
                    "rank_biserial_effect_size": effect,
                }
            )
    table = pd.DataFrame(rows)
    if len(table):
        table["holm_adjusted_p_value"] = _holm(table["raw_p_value"].tolist())
    return table


def table_autocorrelation_ablation() -> pd.DataFrame:
    """Create Table 5 from per-run raw and detrended offline metrics."""
    rows = []
    for path in project_path("outputs").glob("*/runs/depth_*/seed_*/*/metrics.json"):
        metrics = read_json(path)
        if metrics.get("status") != "completed":
            continue
        for label, payload in metrics.get("ablation_metrics", {}).items():
            rows.append(
                {
                    "dataset": metrics["dataset"],
                    "depth": metrics["depth"],
                    "seed": metrics["seed"],
                    "method": metrics["method"],
                    "autocorrelation": "raw autocorrelation" if label.startswith("raw") else "detrended autocorrelation",
                    "warning_precision": payload.get("warning_precision"),
                    "warning_recall": payload.get("warning_recall"),
                    "warning_f1": payload.get("warning_f1"),
                    "false_positive_rate": payload.get("false_positive_rate"),
                    "median_lead_time": payload.get("lead_time_median"),
                }
            )
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .groupby(["autocorrelation"], observed=True)[["warning_precision", "warning_recall", "warning_f1", "false_positive_rate", "median_lead_time"]]
        .mean()
        .reset_index()
        .round(4)
    )


def write_all_tables(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Generate all required aggregate tables."""
    out = project_path("outputs", "combined", "tables")
    out.mkdir(parents=True, exist_ok=True)
    metrics = collect_metrics()
    tables = {"table_01_dataset_summary": dataset_summary(cfg)}
    if len(metrics):
        tables["table_02_main_classification_results"] = table_main_classification(metrics)
        tables["table_03_warning_performance"] = table_warning_performance(metrics)
        tables["table_04_paired_comparisons"] = table_paired_comparisons(metrics, cfg)
        tables["table_05_autocorrelation_ablation"] = table_autocorrelation_ablation()
    else:
        empty = pd.DataFrame()
        tables.update(
            {
                "table_02_main_classification_results": empty,
                "table_03_warning_performance": empty,
                "table_04_paired_comparisons": empty,
                "table_05_autocorrelation_ablation": empty,
            }
        )
    for name, table in tables.items():
        save_table(table, out / f"{name}.csv", out / f"{name}.xlsx")
    return tables

