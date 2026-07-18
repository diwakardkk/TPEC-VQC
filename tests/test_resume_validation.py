from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_phase_config
from src.utils import validate_completed_run, write_json


def _valid_run(tmp_path: Path, epochs: int = 60) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    cfg = load_phase_config("final")
    cfg["training"]["epochs"] = epochs
    cfg["run"] = {"dataset": "make_circles", "depth": 1, "seed": 61, "method": "none"}
    history = pd.DataFrame(
        {
            "epoch": np.arange(1, epochs + 1),
            "train_loss": np.linspace(1.0, 0.5, epochs),
            "validation_loss": np.linspace(1.1, 0.6, epochs),
            "gradient_norm": np.ones(epochs),
            "current_shots": 64,
        }
    )
    history.to_csv(run_dir / "history.csv", index=False)
    for name in ["warnings.csv", "stagnation_events.csv", "test_predictions.csv", "interventions.csv", "resource_accounting.csv"]:
        pd.DataFrame().to_csv(run_dir / name, index=False)
    for name in ["best_weights.npy", "initial_weights.npy"]:
        np.save(run_dir / name, np.zeros((1, 4, 2)))
    (run_dir / "run.log").write_text("ok\n", encoding="utf-8")
    write_json(run_dir / "scaler.json", {"mean": [0, 0], "scale": [1, 1]})
    write_json(run_dir / "config.json", cfg)
    write_json(
        run_dir / "metrics.json",
        {
            "status": "completed",
            "phase": "final",
            "dataset": "make_circles",
            "depth": 1,
            "seed": 61,
            "method": "none",
            "config_hash": cfg["config_hash"],
            "training": {"base_shots": 64, "intervention_shots": 128},
            "test_metrics": {"balanced_accuracy": 0.5},
            "validation_metrics": {"balanced_accuracy": 0.5},
            "resource_metrics": {"cumulative_shots": 1},
        },
    )
    return run_dir


def test_rejects_smoke_length_run(tmp_path: Path) -> None:
    run_dir = _valid_run(tmp_path, epochs=10)
    cfg = load_phase_config("final")
    cfg["run"] = {"dataset": "make_circles", "depth": 1, "seed": 61, "method": "none"}
    valid, reasons = validate_completed_run(run_dir, cfg)
    assert not valid
    assert any("history row count" in reason for reason in reasons)


def test_rejects_mismatched_config_hash(tmp_path: Path) -> None:
    run_dir = _valid_run(tmp_path, epochs=60)
    cfg = load_phase_config("final")
    cfg["run"] = {"dataset": "make_circles", "depth": 1, "seed": 61, "method": "none"}
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    metrics["config_hash"] = "stale"
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    valid, reasons = validate_completed_run(run_dir, cfg)
    assert not valid
    assert "configuration hash mismatch" in reasons


def test_accepts_valid_60_epoch_run(tmp_path: Path) -> None:
    run_dir = _valid_run(tmp_path, epochs=60)
    cfg = load_phase_config("final")
    cfg["run"] = {"dataset": "make_circles", "depth": 1, "seed": 61, "method": "none"}
    valid, reasons = validate_completed_run(run_dir, cfg)
    assert valid, reasons
