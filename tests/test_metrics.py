from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import stagnation_events, warning_metrics


def test_stagnation_ground_truth_and_lead_time() -> None:
    history = pd.DataFrame(
        {
            "epoch": np.arange(1, 8),
            "train_loss": [1.0, 0.99, 0.985, 0.984, 0.984, 0.984, 0.984],
            "train_accuracy": [0.7, 0.7, 0.71, 0.71, 0.71, 0.71, 0.71],
            "warning_emitted": [False, True, False, False, False, False, False],
            "rho_raw": 0.0,
            "rho_detrended": 0.0,
            "gradient_ratio": 0.1,
        }
    )
    events = stagnation_events(history, horizon=3, rel_loss_threshold=0.01, acc_threshold=0.02, eps=1e-8)
    assert events["stagnation_event"].any()
    summary, warnings = warning_metrics(history, events, horizon=3)
    assert summary["number_of_warnings"] == 1
    assert summary["false_warnings"] == 1
    assert warnings.loc[0, "lead_time"] is None


def test_zero_event_warning_handling() -> None:
    history = pd.DataFrame(
        {
            "epoch": [1, 2, 3],
            "train_loss": [1.0, 0.8, 0.6],
            "train_accuracy": [0.5, 0.7, 0.9],
            "warning_emitted": [False, False, False],
            "rho_raw": 0.0,
            "rho_detrended": 0.0,
            "gradient_ratio": 1.0,
        }
    )
    events = stagnation_events(history, horizon=1, rel_loss_threshold=0.01, acc_threshold=0.02, eps=1e-8)
    summary, warnings = warning_metrics(history, events, horizon=1)
    assert warnings.empty
    assert summary["number_of_warnings"] == 0
    assert summary["warning_precision"] is None


def test_cumulative_shot_accounting() -> None:
    qnode_calls = np.array([10, 10, 10])
    shots = np.array([64, 128, 64])
    assert int(np.sum(qnode_calls * shots)) == 2560
