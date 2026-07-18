"""Circuit-execution and shot-accounting helpers."""

from __future__ import annotations

from typing import Any


def epoch_resource_accounting(
    n_train: int,
    n_validation: int,
    batch_size: int,
    n_params: int,
    shots: int | None,
    base_shots: int,
    measurement_mode: str = "finite",
) -> dict[str, Any]:
    """Return exact per-epoch accounting for parameter-shift training plus monitoring."""
    training_qnode_calls = int(batch_size * (2 * n_params + 1))
    validation_qnode_calls = int(n_train + n_validation)
    circuit_executions = training_qnode_calls + validation_qnode_calls
    if shots is None or measurement_mode == "analytic":
        training_shots = evaluation_shots = total_epoch_shots = additional_training_shots = None
    else:
        training_shots = int(training_qnode_calls * shots)
        evaluation_shots = int(validation_qnode_calls * shots)
        total_epoch_shots = int(training_shots + evaluation_shots)
        additional_training_shots = int(training_qnode_calls * max(0, shots - base_shots))
    return {
        "training_qnode_calls": training_qnode_calls,
        "validation_qnode_calls": validation_qnode_calls,
        "test_qnode_calls": 0,
        "parameter_shift_circuit_executions": training_qnode_calls,
        "shots_per_circuit": shots,
        "training_shots": training_shots,
        "evaluation_shots": evaluation_shots,
        "total_epoch_shots": total_epoch_shots,
        "additional_training_shots": additional_training_shots,
        "circuit_executions": circuit_executions,
        "measurement_mode": measurement_mode,
    }


def add_cumulative_accounting(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add cumulative training and total shot counters in-place-compatible rows."""
    cumulative_training = 0
    cumulative_total = 0
    for row in rows:
        if row.get("training_shots") is None:
            row["cumulative_training_shots"] = None
            row["cumulative_total_shots"] = None
            continue
        cumulative_training += int(row["training_shots"])
        cumulative_total += int(row["total_epoch_shots"])
        row["cumulative_training_shots"] = cumulative_training
        row["cumulative_total_shots"] = cumulative_total
    return rows
