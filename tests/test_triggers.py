from __future__ import annotations

import numpy as np

from src.triggers import TriggerController, detrended_autocorrelation, lag1_autocorrelation, matched_random_intervals


def _cfg() -> dict:
    return {
        "runtime": {"epsilon": 1e-8},
        "training": {"base_shots": 64, "intervention_shots": 128, "intervention_duration": 3},
        "triggers": {
            "monitor_window": 5,
            "warning_persistence": 2,
            "gradient_ratio_threshold": 0.25,
            "autocorrelation_threshold": 0.60,
            "max_interventions_per_run": 1,
            "low_gradient_reference_epochs": 3,
            "loss_patience_epochs": 3,
        },
    }


def test_detrending_reduces_linear_trend_autocorrelation() -> None:
    values = np.linspace(0, 10, 30)
    raw = lag1_autocorrelation(values)
    detrended, var = detrended_autocorrelation(values)
    assert raw > 0.9
    assert detrended == 0.0
    assert var < 1e-8


def test_constant_sequence_has_finite_zero_autocorrelation() -> None:
    assert lag1_autocorrelation(np.ones(5)) == 0.0
    rho, var = detrended_autocorrelation(np.ones(5))
    assert rho == 0.0
    assert var == 0.0


def test_warning_persistence_and_max_interventions() -> None:
    cfg = _cfg()
    controller = TriggerController("low_gradient", cfg)
    rows = []
    emitted = 0
    for epoch, grad in enumerate([10, 10, 10, 1, 1, 1, 1], start=1):
        rows.append({"gradient_norm": grad, "train_loss": 1.0})
        update = controller.update(epoch, rows)
        emitted += int(update["warning_emitted"])
    assert emitted == 1
    assert controller.interventions_started == 1


def test_matched_random_count_and_no_overlap() -> None:
    intervals = matched_random_intervals(seed=11, n_interventions=2, epochs=30, duration=5, earliest_epoch=15, max_interventions=2)
    assert len(intervals) == 2
    assert intervals[0][0] >= 15
    assert intervals[0][1] < intervals[1][0]

