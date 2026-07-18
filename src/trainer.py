"""Finite-shot VQC training loop and per-run artifact writing."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .circuit import VQCModel, estimate_epoch_cost, init_weights
from .data import prepare_split_bundle, save_scaler
from .metrics import classification_metrics, offline_rule_metrics, stagnation_events, warning_metrics
from .triggers import TriggerController
from .utils import Timer, package_versions, run_folder, write_json


def _initial_weight_path(dataset: str, depth: int, seed: int) -> Path:
    return run_folder(dataset, depth, seed, "_shared").parent / "initial_weights.npy"


def load_or_create_initial_weights(dataset: str, depth: int, seed: int, cfg: dict[str, Any]) -> np.ndarray:
    """Load shared initial weights for a matched dataset/seed/depth, or create them."""
    path = _initial_weight_path(dataset, depth, seed)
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
    folder = run_folder(dataset, depth, seed, method)
    folder.mkdir(parents=True, exist_ok=True)
    timer = Timer()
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
        batch_size = int(cfg["training"]["batch_size"])
        lr = float(cfg["training"]["learning_rate"])
        n_params = int(np.prod(weights.shape))
        history_rows: list[dict[str, Any]] = []
        best_val_bal = -np.inf
        best_epoch = 0
        best_weights = weights.copy()
        cumulative_shots = 0
        cumulative_exec = 0
        for epoch in range(1, epochs + 1):
            active = controller.is_active(epoch)
            current_shots = intervention_shots if active else base_shots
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
            cumulative_shots += cost["shots"]
            cumulative_exec += cost["circuit_executions"]
            row = {
                "dataset": dataset,
                "seed": seed,
                "depth": depth,
                "method": method,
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
                "gradient_ratio": np.nan,
                "rho_raw": 0.0,
                "rho_detrended": 0.0,
                "residual_variance": 0.0,
                "warning_condition": False,
                "warning_emitted": False,
                "intervention_active": bool(active),
                "current_shots": current_shots,
                "cumulative_shots": int(cumulative_shots),
                "estimated_circuit_executions": int(cumulative_exec),
                "elapsed_seconds": timer.elapsed(),
            }
            history_rows.append(row)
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
        additional_shots = int(history["cumulative_shots"].iloc[-1] - cumulative_exec * base_shots)
        metrics = {
            "status": "completed",
            "dataset": dataset,
            "seed": seed,
            "depth": depth,
            "method": method,
            "best_validation_epoch": int(best_epoch),
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "warning_metrics": warn_summary,
            "ablation_metrics": {"raw_autocorrelation": raw_ablation, "detrended_autocorrelation": detrended_ablation},
            "resource_metrics": {
                "qnode_calls": int(cumulative_exec),
                "estimated_circuit_executions": int(cumulative_exec),
                "cumulative_shots": int(history["cumulative_shots"].iloc[-1]),
                "additional_shots": additional_shots,
                "total_intervention_epochs": int(history["intervention_active"].sum()),
                "number_of_interventions": int(len(controller.intervals if method != "matched_random" else matched_intervals or [])),
                "intervention_intervals": controller.intervals if method != "matched_random" else matched_intervals or [],
                "trainable_parameters": n_params,
            },
            "total_training_time": timer.elapsed(),
            "selected_device": device_name,
            "software_versions": package_versions(),
            "exception": None,
        }
        resolved_cfg = {**cfg, "selected_device": device_name, "run": {"dataset": dataset, "depth": depth, "seed": seed, "method": method}}
        write_json(folder / "config.json", resolved_cfg)
        history.to_csv(folder / "history.csv", index=False)
        warnings.to_csv(folder / "warnings.csv", index=False)
        events.to_csv(folder / "stagnation_events.csv", index=False)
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
            "dataset": dataset,
            "seed": seed,
            "depth": depth,
            "method": method,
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
