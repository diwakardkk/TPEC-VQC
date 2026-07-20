from __future__ import annotations

import numpy as np
import pandas as pd

from src.accounting import epoch_resource_accounting
from src.calibration import select_trigger
from src.config import load_phase_config
from src.metrics import match_warning_events
from src.trainer import run_training
from src.triggers import TriggerController, matched_random_intervals


def test_warning_matching_is_one_to_one() -> None:
    result = match_warning_events([5, 6, 20], [8, 12], horizon=10)
    assert result["true_positives"] == 2
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 0
    assert result["lead_times"] == [3, 6]


def test_resource_accounting_manual_finite_example() -> None:
    row = epoch_resource_accounting(n_train=10, n_validation=4, batch_size=2, n_params=3, shots=128, base_shots=64)
    assert row["training_qnode_calls"] == 14
    assert row["validation_qnode_calls"] == 14
    assert row["training_shots"] == 1792
    assert row["evaluation_shots"] == 1792
    assert row["additional_training_shots"] == 896


def test_resource_accounting_analytic_has_no_shot_total() -> None:
    row = epoch_resource_accounting(n_train=10, n_validation=4, batch_size=2, n_params=3, shots=None, base_shots=64, measurement_mode="analytic")
    assert row["shots_per_circuit"] is None
    assert row["training_shots"] is None
    assert row["total_epoch_shots"] is None


def test_matched_random_zero_interventions() -> None:
    assert matched_random_intervals(seed=61, n_interventions=0, epochs=60, duration=5, earliest_epoch=15, max_interventions=2) == []


def test_matched_random_count_and_no_overlap_revision() -> None:
    intervals = matched_random_intervals(seed=61, n_interventions=2, epochs=60, duration=5, earliest_epoch=15, max_interventions=2)
    assert len(intervals) == 2
    assert intervals[0][0] >= 15
    assert intervals[0][1] < intervals[1][0]


def test_matched_random_records_active_interval_start() -> None:
    cfg = load_phase_config("final")
    controller = TriggerController("matched_random", cfg, matched_intervals=[(15, 19)])
    rows = []
    for epoch in range(1, 16):
        rows.append({"epoch": epoch, "gradient_norm": 1.0, "train_loss": 1.0})
        update = controller.update(epoch, rows)
    assert update["warning_emitted"] is True
    assert update["intervention_scheduled"] is True
    assert controller.intervention_records[0]["actual_start_epoch"] == 15
    assert controller.intervention_records[0]["actual_end_epoch"] == 19


def test_select_trigger_exploratory_fallback() -> None:
    grid = pd.DataFrame(
        [
            {
                "family": "fixed",
                "rho_threshold": 0.3,
                "gradient_ratio_threshold": 0.4,
                "true_positives": 1,
                "warnings_per_run": 1.0,
                "eligible": False,
                "utility": 0.1,
                "micro_precision": 0.5,
                "micro_recall": 0.2,
                "false_positives": 1,
                "expected_intervention_epochs": 5,
            }
        ]
    )
    selected, status = select_trigger(grid)
    assert status == "exploratory"
    assert selected["family"] == "fixed"


def test_development_trajectory_records_trigger_statistics(tmp_path, monkeypatch) -> None:
    cfg = load_phase_config("development")
    cfg["phase"]["output_root"] = str(tmp_path / "outputs" / "development")
    cfg["training"]["epochs"] = 16
    cfg["config_hash"] = "test-hash"
    metrics = run_training("make_circles", 1, 101, "trajectory_collection", cfg, "default.qubit")
    assert metrics["status"] == "completed"
    history = pd.read_csv(tmp_path / "outputs" / "development" / "runs" / "make_circles" / "depth_1" / "seed_101" / "trajectory_collection" / "history.csv")
    assert history["gradient_ratio"].notna().any()
    assert "rho_detrended" in history
