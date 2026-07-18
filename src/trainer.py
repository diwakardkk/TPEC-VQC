"""Finite-shot VQC training loop and per-run artifact writing."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .accounting import add_cumulative_accounting, epoch_resource_accounting
from .circuit import VQCModel, estimate_epoch_cost, init_weights
from .config import output_root
from .data import prepare_split_bundle, save_scaler
from .metrics import classification_metrics, offline_rule_metrics, stagnation_events, warning_metrics
from .triggers import TriggerController
from .utils import Timer, package_versions, run_folder, write_json


def _initial_weight_path(dataset: str, depth: int, seed: int, cfg: dict[str, Any]) -> Path:
    return run_folder(dataset, depth, seed, "_shared", cfg).parent / "initial_weights.npy"


def load_or_create_initial_weights(dataset: str, depth: int, seed: int, cfg: dict[str, Any]) -> np.ndarray:
    """Load shared initial weights for a matched dataset/seed/depth, or create them."""
    path = _initial_weight_path(dataset, depth, seed, cfg)
    if path.exists():
        return np.load(path)
    weights = init_weights(depth, seed, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, weights)
    return weights


def _batch_indices(n: int, batch_size: int, seed: int, epoch: int) -> np.ndarray:
    rng = np.random.default_rng(seed * 100_000 + epoch)
    if batch_size >= n:
        return np.arange(n)
    return rng.choice(n, size=batch_size, replace=False)


def _evaluate(model: VQCModel, x: np.ndarray, y: np.ndarray, weights: np.ndarray, shots: int) -> tuple[dict[str, Any], np.ndarray]:
    probs = model.probabilities(x, weights, shots)
    return classification_metrics(y, probs), probs


def run_training(
    dataset: str,
    depth: int,
    seed: int,
    method: str,
    cfg: dict[str, Any],
    device_name: str,
    force_data: bool = False,
    matched_intervals: list[tuple[int, int]] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Train one method/depth/seed/dataset run and save all required artifacts."""
    logger = logger or logging.getLogger("tpec_vqc")
    folder = run_folder(dataset, depth, seed, method, cfg)
    folder.mkdir(parents=True, exist_ok=True)
    timer = Timer()
    phase = cfg.get("phase", {}).get("name", "legacy")
    try:
        logger.info("Starting run dataset=%s depth=%s seed=%s method=%s device=%s", dataset, depth, seed, method, device_name)
        bundle = prepare_split_bundle(dataset, seed, cfg, force_data, logger)
        save_scaler(folder / "scaler.json", bundle["scaler"])
        np.save(folder / "initial_weights.npy", load_or_create_initial_weights(dataset, depth, seed, cfg))
        weights = np.load(folder / "initial_weights.npy").astype(float)
        model = VQCModel.create(device_name=device_name, n_qubits=cfg["circuit"]["n_qubits"])
        controller = TriggerController(method=method, cfg=cfg, matched_intervals=matched_intervals)
        epochs = int(cfg["training"]["epochs"])
        base_shots = int(cfg["training"]["base_shots"])
        intervention_shots = int(cfg["training"]["intervention_shots"])
        measurement_mode = "analytic" if method == "analytic_shots_none" else "finite"
        batch_size = int(cfg["training"]["batch_size"])
        lr = float(cfg["training"]["learning_rate"])
        n_params = int(np.prod(weights.shape))
        history_rows: list[dict[str, Any]] = []
        resource_rows: list[dict[str, Any]] = []
        best_val_bal = -np.inf
        best_epoch = 0
        best_weights = weights.copy()
        cumulative_shots = 0
        cumulative_exec = 0
        for epoch in range(1, epochs + 1):
            active = False if method in {"none", "trajectory_collection", "finite_shots_64", "analytic_shots_none"} else controller.is_active(epoch)
            current_shots = None if measurement_mode == "analytic" else (intervention_shots if active else base_shots)
            batch = _batch_indices(len(bundle["y_train"]), batch_size, seed, epoch)
            grad, minibatch_loss = model.gradient(weights, bundle["x_train"][batch], bundle["y_train"][batch], current_shots)
            if not np.all(np.isfinite(grad)):
                raise FloatingPointError("Non-finite parameter-shift gradient")
            if epoch == 1 and np.allclose(grad, 0.0):
                raise FloatingPointError("All gradient entries are exactly zero at the first update")
            weights = weights - lr * grad
            grad_norm = float(np.linalg.norm(grad.ravel()))
            train_metrics, _ = _evaluate(model, bundle["x_train"], bundle["y_train"], weights, current_shots)
            val_metrics, _ = _evaluate(model, bundle["x_validation"], bundle["y_validation"], weights, current_shots)
            if val_metrics["balanced_accuracy"] > best_val_bal:
                best_val_bal = float(val_metrics["balanced_accuracy"])
                best_epoch = epoch
                best_weights = weights.copy()
            cost = estimate_epoch_cost(len(bundle["y_train"]), len(bundle["y_validation"]), len(batch), n_params, current_shots)
            resource = epoch_resource_accounting(
                len(bundle["y_train"]),
                len(bundle["y_validation"]),
                len(batch),
                n_params,
                current_shots,
                base_shots,
                measurement_mode,
            )
            resource["epoch"] = epoch
            resource_rows.append(resource)
            cumulative_shots += int(cost["shots"] or 0)
            cumulative_exec += cost["circuit_executions"]
            row = {
                "dataset": dataset,
                "seed": seed,
                "depth": depth,
                "method": method,
                "phase": phase,
                "epoch": epoch,
                "mini_batch_loss": float(minibatch_loss),
                "train_loss": train_metrics["binary_cross_entropy"],
                "validation_loss": val_metrics["binary_cross_entropy"],
                "train_accuracy": train_metrics["accuracy"],
                "train_balanced_accuracy": train_metrics["balanced_accuracy"],
                "validation_accuracy": val_metrics["accuracy"],
                "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
                "gradient_vector": np.asarray(grad, dtype=float).ravel().tolist(),
                "gradient_norm": grad_norm,
                "log_gradient_norm": float(np.log(grad_norm + cfg["runtime"]["epsilon"])),
                "gradient_ratio": np.nan,
                "rho_raw": 0.0,
                "rho_detrended": 0.0,
                "residual_variance": 0.0,
                "warning_condition": False,
                "warning_condition_met": False,
                "warning_emitted": False,
                "intervention_scheduled": False,
                "intervention_started": False,
                "intervention_active": bool(active),
                "intervention_completed": False,
                "intervention_epoch_count": 0,
                "cooldown_active": False,
                "current_shots": current_shots,
                "cumulative_shots": int(cumulative_shots),
                "estimated_circuit_executions": int(cumulative_exec),
                "elapsed_seconds": timer.elapsed(),
            }
            history_rows.append(row)
            if method != "trajectory_collection":
                trigger_update = controller.update(epoch, history_rows)
                history_rows[-1].update(trigger_update)
        history = pd.DataFrame(history_rows)
        events = stagnation_events(
            history,
            horizon=cfg["stagnation"]["future_horizon"],
            rel_loss_threshold=cfg["stagnation"]["relative_loss_improvement_threshold"],
            acc_threshold=cfg["stagnation"]["accuracy_improvement_threshold"],
            eps=cfg["runtime"]["epsilon"],
        )
        history = history.merge(
            events.rename(columns={"stagnation_event": "future_stagnation"})[
                ["epoch", "future_stagnation", "relative_loss_improvement", "accuracy_improvement", "has_future_horizon"]
            ],
            on="epoch",
            how="left",
        )
        warn_summary, warnings = warning_metrics(history, events, cfg["stagnation"]["future_horizon"])
        raw_ablation = offline_rule_metrics(
            history,
            events,
            cfg["stagnation"]["future_horizon"],
            "rho_raw",
            cfg["triggers"]["autocorrelation_threshold"],
            cfg["triggers"]["gradient_ratio_threshold"],
        )
        detrended_ablation = offline_rule_metrics(
            history,
            events,
            cfg["stagnation"]["future_horizon"],
            "rho_detrended",
            cfg["triggers"]["autocorrelation_threshold"],
            cfg["triggers"]["gradient_ratio_threshold"],
        )
        val_metrics, _ = _evaluate(model, bundle["x_validation"], bundle["y_validation"], best_weights, base_shots)
        test_metrics, test_probs = _evaluate(model, bundle["x_test"], bundle["y_test"], best_weights, base_shots)
        test_predictions = pd.DataFrame(
            {
                "y_true": bundle["y_test"],
                "probability_class_1": test_probs,
                "y_pred": (test_probs >= 0.5).astype(int),
            }
        )
        resources = pd.DataFrame(add_cumulative_accounting(resource_rows))
        intervention_df = pd.DataFrame(controller.intervention_records)
        if len(intervention_df):
            for idx, rec in intervention_df.iterrows():
                mask = resources["epoch"].between(int(rec["actual_start_epoch"]), int(rec["actual_end_epoch"]))
                additional_training = int(resources.loc[mask, "additional_training_shots"].fillna(0).sum())
                intervention_df.loc[idx, "additional_training_shots"] = additional_training
                intervention_df.loc[idx, "additional_circuit_executions"] = int(resources.loc[mask, "training_qnode_calls"].sum())
        else:
            intervention_df = pd.DataFrame(
                columns=[
                    "intervention_id",
                    "warning_epoch",
                    "scheduled_start_epoch",
                    "actual_start_epoch",
                    "actual_end_epoch",
                    "planned_duration",
                    "executed_duration",
                    "base_shots",
                    "intervention_shots",
                    "additional_circuit_executions",
                    "additional_training_shots",
                    "completed",
                    "trigger_reason",
                ]
            )
        additional_training_shots = int(resources["additional_training_shots"].fillna(0).sum()) if len(resources) else 0
        total_training_shots = None if measurement_mode == "analytic" else int(resources["training_shots"].fillna(0).sum())
        total_evaluation_shots = None if measurement_mode == "analytic" else int(resources["evaluation_shots"].fillna(0).sum())
        total_shots = None if measurement_mode == "analytic" else int(resources["total_epoch_shots"].fillna(0).sum())
        additional_shots = additional_training_shots
        metrics = {
            "status": "completed",
            "phase": phase,
            "dataset": dataset,
            "seed": seed,
            "depth": depth,
            "method": method,
            "config_hash": cfg.get("config_hash"),
            "training": {
                "epochs": epochs,
                "base_shots": base_shots,
                "intervention_shots": intervention_shots,
                "measurement_mode": measurement_mode,
            },
            "best_validation_epoch": int(best_epoch),
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "warning_metrics": warn_summary,
            "ablation_metrics": {"raw_autocorrelation": raw_ablation, "detrended_autocorrelation": detrended_ablation},
            "resource_metrics": {
                "qnode_calls": int(cumulative_exec),
                "estimated_circuit_executions": int(cumulative_exec),
                "cumulative_shots": total_shots,
                "additional_shots": additional_shots,
                "additional_training_shots": additional_training_shots,
                "total_training_shots": total_training_shots,
                "total_evaluation_shots": total_evaluation_shots,
                "total_shots": total_shots,
                "total_intervention_epochs": int(history["intervention_active"].sum()),
                "number_of_interventions": int(len(controller.intervals if method != "matched_random" else matched_intervals or [])),
                "intervention_intervals": controller.intervals if method != "matched_random" else matched_intervals or [],
                "trainable_parameters": n_params,
            },
            "warning_count": warn_summary.get("number_of_warnings", 0),
            "true_positive_warning_count": int(len(warnings[warnings.get("true_positive", pd.Series(dtype=bool)).astype(bool)])) if len(warnings) else 0,
            "false_positive_warning_count": warn_summary.get("false_warnings", 0),
            "stagnation_event_count": warn_summary.get("number_of_stagnation_events", 0),
            "executed_intervention_count": int(len(intervention_df)),
            "executed_intervention_epochs": int(history["intervention_active"].sum()),
            "scheduled_intervention_count": int(history["intervention_scheduled"].astype(bool).sum()) if "intervention_scheduled" in history else 0,
            "additional_training_shots": additional_training_shots,
            "total_training_shots": total_training_shots,
            "total_evaluation_shots": total_evaluation_shots,
            "total_shots": total_shots,
            "circuit_executions": int(cumulative_exec),
            "runtime_seconds": timer.elapsed(),
            "total_training_time": timer.elapsed(),
            "selected_device": device_name,
            "software_versions": package_versions(),
            "exception": None,
        }
        resolved_cfg = {**cfg, "selected_device": device_name, "run": {"dataset": dataset, "depth": depth, "seed": seed, "method": method}}
        resolved_cfg["config_hash"] = cfg.get("config_hash")
        write_json(folder / "config.json", resolved_cfg)
        history.to_csv(folder / "history.csv", index=False)
        warnings.to_csv(folder / "warnings.csv", index=False)
        events.to_csv(folder / "stagnation_events.csv", index=False)
        intervention_df.to_csv(folder / "interventions.csv", index=False)
        resources.to_csv(folder / "resource_accounting.csv", index=False)
        test_predictions.to_csv(folder / "test_predictions.csv", index=False)
        np.save(folder / "best_weights.npy", best_weights)
        write_json(folder / "metrics.json", metrics)
        (folder / "run.log").write_text(
            f"completed dataset={dataset} depth={depth} seed={seed} method={method} runtime={timer.elapsed():.3f}\n",
            encoding="utf-8",
        )
        logger.info("Completed run dataset=%s depth=%s seed=%s method=%s", dataset, depth, seed, method)
        return metrics
    except Exception as exc:
        tb = traceback.format_exc()
        logger.error("Run failed dataset=%s depth=%s seed=%s method=%s: %s", dataset, depth, seed, method, exc)
        failed = {
            "status": "failed",
            "phase": phase,
            "dataset": dataset,
            "seed": seed,
            "depth": depth,
            "method": method,
            "config_hash": cfg.get("config_hash"),
            "selected_device": device_name,
            "total_training_time": timer.elapsed(),
            "software_versions": package_versions(),
            "exception": {"type": type(exc).__name__, "message": str(exc), "traceback": tb},
        }
        write_json(folder / "metrics.json", failed)
        (folder / "run.log").write_text(tb, encoding="utf-8")
        if cfg.get("runtime", {}).get("fail_fast", False):
            raise
        return failed
