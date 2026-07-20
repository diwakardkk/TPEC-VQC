"""Warning and intervention trigger logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


def lag1_autocorrelation(values: np.ndarray, eps: float = 1e-8) -> float:
    """Numerically stable lag-one autocorrelation, returning 0 for near-constant data."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2 or np.nanvar(arr) < eps:
        return 0.0
    x0 = arr[:-1] - np.mean(arr[:-1])
    x1 = arr[1:] - np.mean(arr[1:])
    denom = np.sqrt(np.sum(x0**2) * np.sum(x1**2))
    if denom < eps:
        return 0.0
    return float(np.clip(np.sum(x0 * x1) / denom, -1.0, 1.0))


def detrended_autocorrelation(values: np.ndarray, eps: float = 1e-8) -> tuple[float, float]:
    """Return lag-one autocorrelation after removing a first-order trend and residual variance."""
    arr = np.asarray(values, dtype=float)
    if arr.size < 2 or np.nanvar(arr) < eps:
        return 0.0, 0.0
    x = np.arange(arr.size, dtype=float)
    slope, intercept = np.polyfit(x, arr, deg=1)
    residuals = arr - (slope * x + intercept)
    variance = float(np.var(residuals))
    return lag1_autocorrelation(residuals, eps=eps), variance


def trajectory_stats(gradient_norms: list[float], window: int, eps: float) -> dict[str, float]:
    """Compute raw and detrended trajectory persistence statistics."""
    recent = np.asarray(gradient_norms[-window:], dtype=float)
    z = np.log(recent + eps)
    rho_raw = lag1_autocorrelation(z, eps=eps)
    rho_detrended, residual_variance = detrended_autocorrelation(z, eps=eps)
    return {
        "rho_raw": float(rho_raw),
        "rho_detrended": float(rho_detrended),
        "residual_variance": float(residual_variance),
    }


def percentile_rank(value: float, previous_values: list[float]) -> float:
    """Return the percentile rank of value among previous finite values."""
    vals = np.asarray([v for v in previous_values if np.isfinite(v)], dtype=float)
    if vals.size == 0 or not np.isfinite(value):
        return np.nan
    return float(np.mean(vals <= value))


def matched_random_intervals(
    seed: int,
    n_interventions: int,
    epochs: int,
    duration: int,
    earliest_epoch: int,
    max_interventions: int,
) -> list[tuple[int, int]]:
    """Generate deterministic, non-overlapping random intervention intervals."""
    n = min(int(n_interventions), int(max_interventions))
    if n <= 0:
        return []
    candidates = np.arange(earliest_epoch, epochs - duration + 2, dtype=int)
    rng = np.random.default_rng(seed + 9001)
    rng.shuffle(candidates)
    intervals: list[tuple[int, int]] = []
    for start in candidates:
        end = int(start + duration - 1)
        if all(end < s or start > e for s, e in intervals):
            intervals.append((int(start), end))
            if len(intervals) == n:
                break
    return sorted(intervals)


@dataclass
class TriggerController:
    """Shared warning/intervention controller for all trigger methods."""

    method: str
    cfg: dict[str, Any]
    matched_intervals: list[tuple[int, int]] | None = None
    consecutive: int = 0
    interventions_started: int = 0
    active_until: int = 0
    cooldown_until: int = 0
    intervals: list[tuple[int, int]] = field(default_factory=list)
    intervention_records: list[dict[str, Any]] = field(default_factory=list)
    g_initial: float | None = None

    def is_active(self, epoch: int) -> bool:
        """Return whether intervention shots are active for this epoch."""
        if self.method == "matched_random":
            return any(start <= epoch <= end for start, end in (self.matched_intervals or []))
        return epoch <= self.active_until

    def _state(self, epoch: int) -> str:
        if self.is_active(epoch):
            return "active"
        if epoch <= self.cooldown_until:
            return "cooldown"
        if self.interventions_started >= self.cfg["triggers"]["max_interventions_per_run"]:
            return "completed"
        return "inactive"

    def update(self, epoch: int, history_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Update trigger state after an epoch has been evaluated."""
        tr = self.cfg["triggers"]
        train = self.cfg["training"]
        eps = self.cfg["runtime"]["epsilon"]
        base = train["base_shots"]
        inter = train["intervention_shots"]
        duration = train["intervention_duration"]
        max_int = tr["max_interventions_per_run"]
        epochs = int(train.get("epochs", 10**9))
        gradient_norms = [float(r["gradient_norm"]) for r in history_rows]
        stats = {"rho_raw": 0.0, "rho_detrended": 0.0, "residual_variance": 0.0}
        if len(gradient_norms) >= 2:
            stats = trajectory_stats(gradient_norms, min(len(gradient_norms), tr["monitor_window"]), eps)
        if len(gradient_norms) >= tr["low_gradient_reference_epochs"] and self.g_initial is None:
            ref = gradient_norms[: tr["low_gradient_reference_epochs"]]
            self.g_initial = float(np.median(ref))
        recent_window = gradient_norms[-tr["monitor_window"] :] if gradient_norms else []
        recent_median = float(np.median(recent_window)) if recent_window else np.nan
        gradient_ratio = recent_median / (self.g_initial + eps) if self.g_initial is not None else np.nan
        previous_rhos = [float(r.get("rho_detrended", np.nan)) for r in history_rows[:-1]]
        if sum(np.isfinite(previous_rhos)) >= 10:
            persistence_percentile = percentile_rank(stats["rho_detrended"], previous_rhos)
        else:
            persistence_percentile = np.nan
        gradient_attenuation = 1.0 - min(1.0, gradient_ratio) if np.isfinite(gradient_ratio) else np.nan
        tpec_score = persistence_percentile * gradient_attenuation if np.isfinite(persistence_percentile) and np.isfinite(gradient_attenuation) else np.nan
        condition = False
        reason = ""
        if self.method == "loss_patience" and epoch >= tr["loss_patience_epochs"]:
            losses = np.asarray([float(r["train_loss"]) for r in history_rows], dtype=float)
            recent = losses[-tr["loss_patience_epochs"] :]
            previous_best = np.min(losses[: -tr["loss_patience_epochs"]]) if len(losses) > tr["loss_patience_epochs"] else losses[0]
            condition = np.min(recent) > previous_best * (1.0 - 0.01)
            reason = "loss_patience"
        elif self.method == "low_gradient" and self.g_initial is not None and len(gradient_norms) >= tr["monitor_window"]:
            condition = gradient_ratio < tr["gradient_ratio_threshold"]
            reason = "low_gradient"
        elif self.method == "tpec" and self.g_initial is not None and len(gradient_norms) >= tr["monitor_window"]:
            family = tr.get("selected_family", "fixed")
            if family == "adaptive_percentile":
                condition = np.isfinite(tpec_score) and tpec_score >= tr.get("score_threshold", 0.40)
                reason = "tpec_adaptive_percentile"
            else:
                condition = (stats["rho_detrended"] > tr["autocorrelation_threshold"]) and (gradient_ratio < tr["gradient_ratio_threshold"])
                reason = "tpec_fixed"
        elif self.method == "matched_random":
            starts = [s for s, _ in (self.matched_intervals or [])]
            condition = epoch in starts
            reason = "matched_random"
        if self.method in {"none"}:
            condition = False
        if condition:
            self.consecutive += 1
        else:
            self.consecutive = 0
        persistence_met = self.method in {"loss_patience", "low_gradient", "tpec"} and self.consecutive >= tr["warning_persistence"]
        matched_start = self.method == "matched_random" and condition
        state = self._state(epoch)
        matched_can_start = (
            self.method == "matched_random"
            and condition
            and self.interventions_started < max_int
            and not any(int(r["scheduled_start_epoch"]) == epoch for r in self.intervention_records)
        )
        can_start = matched_can_start or (self.interventions_started < max_int and state == "inactive")
        warning_emitted = bool((persistence_met or matched_start) and can_start)
        start_epoch = None
        end_epoch = None
        scheduled = False
        completed = False
        if warning_emitted:
            start_epoch = epoch + 1 if self.method != "matched_random" else epoch
            end_epoch = start_epoch + duration - 1
            if end_epoch <= epochs:
                scheduled = True
                self.active_until = max(self.active_until, end_epoch)
                self.cooldown_until = end_epoch + duration
                self.interventions_started += 1
                self.intervals.append((int(start_epoch), int(end_epoch)))
                self.intervention_records.append(
                    {
                        "intervention_id": self.interventions_started,
                        "warning_epoch": int(epoch),
                        "scheduled_start_epoch": int(start_epoch),
                        "actual_start_epoch": int(start_epoch),
                        "actual_end_epoch": int(end_epoch),
                        "planned_duration": int(duration),
                        "executed_duration": int(duration),
                        "base_shots": int(base),
                        "intervention_shots": int(inter),
                        "additional_circuit_executions": 0,
                        "additional_training_shots": 0,
                        "completed": True,
                        "trigger_reason": reason,
                    }
                )
                self.consecutive = 0
            else:
                warning_emitted = False
        completed = bool(epoch == self.active_until and self.active_until > 0)
        return {
            **stats,
            "gradient_ratio": float(gradient_ratio) if np.isfinite(gradient_ratio) else np.nan,
            "persistence_percentile": float(persistence_percentile) if np.isfinite(persistence_percentile) else np.nan,
            "gradient_attenuation": float(gradient_attenuation) if np.isfinite(gradient_attenuation) else np.nan,
            "tpec_score": float(tpec_score) if np.isfinite(tpec_score) else np.nan,
            "warning_condition": bool(condition),
            "warning_condition_met": bool(condition),
            "warning_emitted": warning_emitted,
            "trigger_reason": reason if warning_emitted else "",
            "intervention_scheduled": scheduled,
            "intervention_started": scheduled,
            "intervention_start_epoch": start_epoch,
            "intervention_end_epoch": end_epoch,
            "intervention_active": bool(self.is_active(epoch)),
            "intervention_completed": completed,
            "intervention_epoch_count": int(sum(1 for start, end in self.intervals if start <= epoch <= end)),
            "cooldown_active": bool(epoch <= self.cooldown_until and not self.is_active(epoch)),
            "controller_state": self._state(epoch),
            "intervention_duration": duration if warning_emitted else 0,
            "additional_shots": int((inter - base) * duration) if warning_emitted else 0,
        }
