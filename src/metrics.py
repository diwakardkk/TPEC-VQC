"""Classification, stagnation and warning metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Compute required binary classification metrics."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    pred = (probs >= 0.5).astype(int)
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": auc,
        "binary_cross_entropy": float(log_loss(y_true, probs, labels=[0, 1])),
        "confusion_matrix": cm.tolist(),
    }


def stagnation_events(history: pd.DataFrame, horizon: int, rel_loss_threshold: float, acc_threshold: float, eps: float) -> pd.DataFrame:
    """Label epochs whose next horizon shows weak loss and accuracy improvement."""
    rows = []
    losses = history["train_loss"].to_numpy(float)
    acc = history["train_accuracy"].to_numpy(float)
    epochs = history["epoch"].to_numpy(int)
    for i, epoch in enumerate(epochs):
        if i + horizon >= len(history):
            rows.append(
                {
                    "epoch": int(epoch),
                    "has_future_horizon": False,
                    "relative_loss_improvement": np.nan,
                    "accuracy_improvement": np.nan,
                    "stagnation_event": False,
                }
            )
            continue
        future_slice = slice(i + 1, i + horizon + 1)
        rel_improve = (losses[i] - np.min(losses[future_slice])) / (abs(losses[i]) + eps)
        acc_improve = np.max(acc[future_slice]) - acc[i]
        event = (rel_improve < rel_loss_threshold) and (acc_improve < acc_threshold)
        rows.append(
            {
                "epoch": int(epoch),
                "has_future_horizon": True,
                "relative_loss_improvement": float(rel_improve),
                "accuracy_improvement": float(acc_improve),
                "stagnation_event": bool(event),
            }
        )
    return pd.DataFrame(rows)


def stagnation_onsets(events: pd.DataFrame) -> list[int]:
    """Return first epochs of contiguous stagnation-event regions."""
    if events.empty or "stagnation_event" not in events:
        return []
    flags = events["stagnation_event"].astype(bool).to_numpy()
    epochs = events["epoch"].to_numpy(int)
    onsets: list[int] = []
    previous = False
    for epoch, flag in zip(epochs, flags):
        if flag and not previous:
            onsets.append(int(epoch))
        previous = bool(flag)
    return onsets


def match_warning_events(warning_epochs: list[int] | np.ndarray, stagnation_onset_epochs: list[int] | np.ndarray, horizon: int = 10) -> dict[str, Any]:
    """Match warnings to the earliest eligible unmatched future stagnation onset."""
    warnings = [int(w) for w in sorted(warning_epochs)]
    events = [int(e) for e in sorted(stagnation_onset_epochs)]
    matched_events: set[int] = set()
    pairs: list[dict[str, int]] = []
    false_positives = 0
    for warning in warnings:
        eligible = [event for event in events if event not in matched_events and 1 <= event - warning <= horizon]
        if eligible:
            event = eligible[0]
            matched_events.add(event)
            pairs.append({"warning_epoch": warning, "stagnation_epoch": event, "lead_time": event - warning})
        else:
            false_positives += 1
    false_negatives = len(events) - len(matched_events)
    lead_times = [pair["lead_time"] for pair in pairs]
    return {
        "true_positives": len(pairs),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "matched_event_pairs": pairs,
        "lead_times": lead_times,
    }


def warning_metrics(history: pd.DataFrame, events: pd.DataFrame, horizon: int) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score warnings against future stagnation events."""
    columns = [
        "warning_epoch",
        "rho_raw",
        "rho_detrended",
        "gradient_ratio",
        "future_stagnation",
        "stagnation_epoch",
        "lead_time",
        "true_positive",
        "false_positive",
        "intervention_started",
        "intervention_duration",
        "additional_shots",
    ]
    warnings = history[history["warning_emitted"].astype(bool)].copy()
    event_epochs = np.asarray(stagnation_onsets(events), dtype=int)
    match = match_warning_events(warnings["epoch"].to_numpy(int) if len(warnings) else [], event_epochs, horizon)
    pair_by_warning = {pair["warning_epoch"]: pair for pair in match["matched_event_pairs"]}
    rows = []
    lead_times: list[int] = []
    for _, row in warnings.iterrows():
        epoch = int(row["epoch"])
        pair = pair_by_warning.get(epoch)
        is_tp = pair is not None
        stag_epoch = int(pair["stagnation_epoch"]) if pair else None
        lead = int(pair["lead_time"]) if pair else None
        if lead is not None:
            lead_times.append(lead)
        rows.append(
            {
                "warning_epoch": epoch,
                "rho_raw": float(row.get("rho_raw", np.nan)),
                "rho_detrended": float(row.get("rho_detrended", np.nan)),
                "gradient_ratio": float(row.get("gradient_ratio", np.nan)),
                "future_stagnation": bool(is_tp),
                "stagnation_epoch": stag_epoch,
                "lead_time": lead,
                "true_positive": bool(is_tp),
                "false_positive": bool(not is_tp),
                "intervention_started": bool(row.get("intervention_started", False)),
                "intervention_duration": int(row.get("intervention_duration", 0)),
                "additional_shots": int(row.get("additional_shots", 0)),
            }
        )
    tp = int(match["true_positives"])
    precision = tp / len(warnings) if len(warnings) else np.nan
    recall = tp / len(event_epochs) if len(event_epochs) else np.nan
    f1 = 2 * precision * recall / (precision + recall) if np.isfinite(precision) and np.isfinite(recall) and precision + recall > 0 else np.nan
    lead_arr = np.asarray(lead_times, dtype=float)
    summary = {
        "warning_precision": float(precision) if np.isfinite(precision) else None,
        "warning_recall": float(recall) if np.isfinite(recall) else None,
        "warning_f1": float(f1) if np.isfinite(f1) else None,
        "lead_time_mean": float(np.mean(lead_arr)) if len(lead_arr) else None,
        "lead_time_median": float(np.median(lead_arr)) if len(lead_arr) else None,
        "lead_time_std": float(np.std(lead_arr, ddof=1)) if len(lead_arr) > 1 else None,
        "lead_time_iqr": float(np.percentile(lead_arr, 75) - np.percentile(lead_arr, 25)) if len(lead_arr) else None,
        "false_warnings": int(match["false_positives"]),
        "false_negatives": int(match["false_negatives"]),
        "number_of_warnings": int(len(warnings)),
        "number_of_stagnation_events": int(len(event_epochs)),
    }
    return summary, pd.DataFrame(rows, columns=columns)


def offline_rule_metrics(history: pd.DataFrame, events: pd.DataFrame, horizon: int, rho_col: str, rho_threshold: float, grad_threshold: float) -> dict[str, Any]:
    """Evaluate raw/detrended autocorrelation warning rules offline."""
    offline = history.copy()
    offline["warning_emitted"] = (offline[rho_col] > rho_threshold) & (offline["gradient_ratio"] < grad_threshold)
    summary, warning_df = warning_metrics(offline, events, horizon)
    false_rate = summary["false_warnings"] / len(warning_df) if len(warning_df) else np.nan
    return {
        **summary,
        "false_positive_rate": float(false_rate) if np.isfinite(false_rate) else None,
    }
