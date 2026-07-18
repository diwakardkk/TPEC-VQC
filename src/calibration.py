"""Development trajectory calibration for frozen TPEC triggers."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import config_hash, output_root, project_path
from .metrics import match_warning_events, stagnation_onsets
from .triggers import percentile_rank
from .utils import save_table, write_json


def warning_epochs_from_rule(history: pd.DataFrame, family: str, params: dict[str, float], cfg: dict[str, Any]) -> list[int]:
    """Evaluate one candidate trigger rule offline on a trajectory."""
    tr = cfg["triggers"]
    duration = int(cfg["training"]["intervention_duration"])
    cooldown_until = 0
    active_until = 0
    consecutive = 0
    warnings: list[int] = []
    for idx, row in history.iterrows():
        epoch = int(row["epoch"])
        if epoch <= active_until or epoch <= cooldown_until:
            continue
        condition = False
        if family == "adaptive_percentile":
            previous = history.loc[: idx - 1, "rho_detrended"].dropna().astype(float).tolist()
            if len(previous) >= 10:
                persistence = percentile_rank(float(row["rho_detrended"]), previous)
                attenuation = 1.0 - min(1.0, float(row["gradient_ratio"])) if np.isfinite(row["gradient_ratio"]) else np.nan
                score = persistence * attenuation if np.isfinite(persistence) and np.isfinite(attenuation) else np.nan
                condition = np.isfinite(score) and score >= params["score_threshold"]
        else:
            condition = float(row["rho_detrended"]) > params["rho_threshold"] and float(row["gradient_ratio"]) < params["gradient_ratio_threshold"]
        consecutive = consecutive + 1 if condition else 0
        if consecutive >= tr["warning_persistence"]:
            start = epoch + 1
            end = start + duration - 1
            if end <= int(cfg["training"]["epochs"]):
                warnings.append(epoch)
                active_until = end
                cooldown_until = end + duration
                consecutive = 0
    return warnings


def evaluate_candidate_grid(trajectory_paths: list[Path], cfg: dict[str, Any]) -> pd.DataFrame:
    """Evaluate all adaptive and fixed candidate rules on development trajectories."""
    rows: list[dict[str, Any]] = []
    candidates: list[tuple[str, dict[str, float]]] = []
    for threshold in cfg["triggers"]["score_thresholds"]:
        candidates.append(("adaptive_percentile", {"score_threshold": float(threshold)}))
    for rho in cfg["triggers"]["rho_thresholds"]:
        for grad in cfg["triggers"]["gradient_ratio_thresholds"]:
            candidates.append(("fixed", {"rho_threshold": float(rho), "gradient_ratio_threshold": float(grad)}))
    for family, params in candidates:
        tp = fp = fn = warnings_total = runs_warned = 0
        lead_times: list[int] = []
        per_run_f1: list[float] = []
        expected_intervention_epochs = 0
        for path in trajectory_paths:
            history = pd.read_csv(path)
            event_epochs = stagnation_onsets(history.rename(columns={"future_stagnation": "stagnation_event"}))
            warnings = warning_epochs_from_rule(history, family, params, cfg)
            match = match_warning_events(warnings, event_epochs, cfg["stagnation"]["future_horizon"])
            tp += match["true_positives"]
            fp += match["false_positives"]
            fn += match["false_negatives"]
            warnings_total += len(warnings)
            runs_warned += int(len(warnings) > 0)
            expected_intervention_epochs += len(warnings) * int(cfg["training"]["intervention_duration"])
            lead_times.extend(match["lead_times"])
            precision = match["true_positives"] / len(warnings) if warnings else np.nan
            recall = match["true_positives"] / len(event_epochs) if event_epochs else np.nan
            if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0:
                per_run_f1.append(2 * precision * recall / (precision + recall))
        precision = tp / (tp + fp) if tp + fp else np.nan
        recall = tp / (tp + fn) if tp + fn else np.nan
        micro_f1 = 2 * precision * recall / (precision + recall) if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else np.nan
        n_runs = len(trajectory_paths)
        median_lead = float(np.median(lead_times)) if lead_times else np.nan
        false_warnings_per_run = fp / n_runs if n_runs else np.nan
        intervention_epoch_fraction = expected_intervention_epochs / (n_runs * int(cfg["training"]["epochs"])) if n_runs else np.nan
        eligible = (
            np.isfinite(precision)
            and np.isfinite(recall)
            and precision >= 0.45
            and recall >= 0.30
            and np.isfinite(median_lead)
            and median_lead >= 2
            and 0.20 <= runs_warned / n_runs <= 0.80
            and warnings_total / n_runs <= 2.0
        )
        utility = micro_f1 + 0.05 * (median_lead / cfg["stagnation"]["future_horizon"]) - 0.20 * false_warnings_per_run - 0.10 * intervention_epoch_fraction if np.isfinite(micro_f1) else np.nan
        rows.append(
            {
                "family": family,
                **params,
                "micro_precision": precision,
                "micro_recall": recall,
                "micro_f1": micro_f1,
                "macro_f1": float(np.mean(per_run_f1)) if per_run_f1 else np.nan,
                "false_warnings_per_run": false_warnings_per_run,
                "warnings_per_run": warnings_total / n_runs if n_runs else np.nan,
                "median_lead_time": median_lead,
                "fraction_runs_warned": runs_warned / n_runs if n_runs else np.nan,
                "fraction_events_detected": recall,
                "expected_intervention_epochs": expected_intervention_epochs,
                "intervention_epoch_fraction": intervention_epoch_fraction,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "eligible": eligible,
                "utility": utility,
            }
        )
    return pd.DataFrame(rows)


def select_trigger(grid: pd.DataFrame) -> tuple[dict[str, Any], str]:
    """Select a frozen trigger using the specified utility and deterministic fallback."""
    eligible = grid[grid["eligible"].astype(bool)].copy()
    status = "eligible"
    if eligible.empty:
        eligible = grid[(grid["true_positives"] > 0) & (grid["warnings_per_run"] <= 2.0)].copy()
        status = "exploratory"
    if eligible.empty:
        raise ValueError("Calibration failed: no candidate produced a true-positive warning")
    family_order = {"adaptive_percentile": 0, "fixed": 1}
    eligible["family_rank"] = eligible["family"].map(family_order).fillna(2)
    eligible = eligible.sort_values(
        ["utility", "micro_precision", "micro_recall", "false_positives", "expected_intervention_epochs", "family_rank"],
        ascending=[False, False, False, True, True, True],
    )
    selected = eligible.iloc[0].replace({np.nan: None}).to_dict()
    selected["calibration_status"] = status
    return selected, status


def git_commit_hash() -> str | None:
    """Return the current git commit hash where available."""
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_path(), check=True, capture_output=True, text=True)
        return result.stdout.strip()
    except Exception:
        return None


def write_calibration_outputs(grid: pd.DataFrame, selected: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Persist calibration grid, frozen trigger and report files."""
    out = output_root(cfg) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    grid = grid.copy()
    grid["selected"] = False
    match_cols = ["family", "score_threshold", "rho_threshold", "gradient_ratio_threshold"]
    mask = grid["family"].eq(selected["family"])
    for col in match_cols[1:]:
        if selected.get(col) is not None and col in grid:
            mask &= grid[col].fillna(-999).eq(selected[col])
    grid.loc[mask, "selected"] = True
    save_table(grid, out / "calibration_grid.csv", out / "calibration_grid.xlsx")
    payload = {
        "selected_trigger_family": selected["family"],
        "selected_thresholds": {
            "score_threshold": selected.get("score_threshold"),
            "rho_threshold": selected.get("rho_threshold"),
            "gradient_ratio_threshold": selected.get("gradient_ratio_threshold"),
        },
        "warning_persistence": cfg["triggers"]["warning_persistence"],
        "monitoring_window": cfg["triggers"]["monitor_window"],
        "calibration_utility": selected.get("utility"),
        "micro_warning_metrics": {
            "precision": selected.get("micro_precision"),
            "recall": selected.get("micro_recall"),
            "f1": selected.get("micro_f1"),
        },
        "macro_warning_metrics": {"f1": selected.get("macro_f1")},
        "number_of_development_trajectories": int(grid["family"].count() / (len(cfg["triggers"]["score_thresholds"]) + len(cfg["triggers"]["rho_thresholds"]) * len(cfg["triggers"]["gradient_ratio_thresholds"]))),
        "development_seeds": cfg["split"]["seeds"],
        "selection_timestamp": datetime.now(timezone.utc).isoformat(),
        "calibration_status": selected["calibration_status"],
        "configuration_hash": cfg["config_hash"],
        "git_commit_hash": git_commit_hash(),
    }
    write_json(out / "selected_trigger.json", payload)
    with (out / "selected_trigger.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    report = (
        f"Development seeds: {cfg['split']['seeds']}\n"
        f"Candidate rules evaluated: {len(grid)}\n"
        f"Selected rule: {payload['selected_trigger_family']} {payload['selected_thresholds']}\n"
        "Selection used development warning labels only; test accuracy was not used.\n"
        f"Calibration status: {payload['calibration_status']}\n"
        f"Configuration hash: {cfg['config_hash']}\n"
    )
    (out / "calibration_report.txt").write_text(report, encoding="utf-8")
    (out / "CALIBRATION_INTEGRITY_REPORT.txt").write_text(report, encoding="utf-8")
    return payload


def apply_selected_trigger_to_final_config(selected_path: Path) -> None:
    """Copy frozen trigger values into config/final_config.yaml."""
    selected = json.loads(Path(selected_path).read_text(encoding="utf-8"))
    path = project_path("config", "final_config.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    tr = cfg["triggers"]
    tr["selected_family"] = selected["selected_trigger_family"]
    thresholds = selected["selected_thresholds"]
    if thresholds.get("score_threshold") is not None:
        tr["score_threshold"] = float(thresholds["score_threshold"])
    if thresholds.get("rho_threshold") is not None:
        tr["autocorrelation_threshold"] = float(thresholds["rho_threshold"])
    if thresholds.get("gradient_ratio_threshold") is not None:
        tr["gradient_ratio_threshold"] = float(thresholds["gradient_ratio_threshold"])
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
