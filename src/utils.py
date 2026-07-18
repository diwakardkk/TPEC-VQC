"""Shared I/O, logging and reproducibility utilities."""

from __future__ import annotations

import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

from .config import output_root, project_path


def to_builtin(obj: Any) -> Any:
    """Convert NumPy and Path objects into JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(to_builtin(payload), handle, indent=2, sort_keys=True)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read JSON into a dictionary."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    """Write YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(to_builtin(payload), handle, sort_keys=False)


def setup_logging(master_log: str | Path | None = None, run_log: str | Path | None = None) -> logging.Logger:
    """Configure root logging for master and per-run logs."""
    logger = logging.getLogger("tpec_vqc")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    for file_path in [master_log, run_log]:
        if file_path is None:
            continue
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def package_versions() -> dict[str, str]:
    """Return package versions useful for run provenance."""
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__,
    }
    try:
        import pennylane as qml

        versions["pennylane"] = qml.__version__
    except Exception:
        versions["pennylane"] = "not_importable"
    return versions


def save_table(df: pd.DataFrame, csv_path: str | Path, xlsx_path: str | Path) -> None:
    """Save a table as CSV and lightly formatted XLSX."""
    csv_path = Path(csv_path)
    xlsx_path = Path(xlsx_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="table")
        ws = writer.book["table"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = cell.font.copy(bold=True)
        for column_cells in ws.columns:
            max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
            ws.column_dimensions[column_cells[0].column_letter].width = min(max(max_len + 2, 10), 42)


def run_folder(dataset: str, depth: int, seed: int, method: str, cfg: dict[str, Any] | None = None) -> Path:
    """Return the run output directory for one experiment."""
    root = output_root(cfg)
    phase = cfg.get("phase", {}).get("name") if cfg else None
    if phase == "development":
        return root / "runs" / dataset / f"depth_{depth}" / f"seed_{seed}" / method
    if phase == "final":
        return root / dataset / "runs" / f"depth_{depth}" / f"seed_{seed}" / method
    if phase == "diagnostic":
        return project_path("outputs", "diagnostics", "exact_vs_finite", dataset, f"depth_{depth}", f"seed_{seed}", method)
    return root / dataset / "runs" / f"depth_{depth}" / f"seed_{seed}" / method


def run_is_completed(folder: str | Path) -> bool:
    """Check that all mandatory run artifacts exist and metrics status is completed."""
    folder = Path(folder)
    mandatory = [
        "config.json",
        "history.csv",
        "warnings.csv",
        "stagnation_events.csv",
        "metrics.json",
        "test_predictions.csv",
        "best_weights.npy",
        "initial_weights.npy",
        "scaler.json",
        "run.log",
    ]
    if not all((folder / item).exists() for item in mandatory):
        return False
    try:
        return read_json(folder / "metrics.json").get("status") == "completed"
    except Exception:
        return False


def validate_completed_run(run_dir: Path, expected_config: dict[str, Any]) -> tuple[bool, list[str]]:
    """Strictly validate that a saved run matches the requested configuration."""
    reasons: list[str] = []
    run_dir = Path(run_dir)
    mandatory = [
        "config.json",
        "history.csv",
        "warnings.csv",
        "stagnation_events.csv",
        "metrics.json",
        "test_predictions.csv",
        "best_weights.npy",
        "initial_weights.npy",
        "scaler.json",
        "run.log",
    ]
    if expected_config.get("phase", {}).get("name") == "final":
        mandatory += ["interventions.csv", "resource_accounting.csv"]
    for name in mandatory:
        path = run_dir / name
        if not path.exists():
            reasons.append(f"missing required file: {name}")
        elif not path.is_file():
            reasons.append(f"required path is not a file: {name}")
    if reasons:
        return False, reasons
    try:
        metrics = read_json(run_dir / "metrics.json")
    except Exception as exc:
        return False, [f"metrics.json unreadable: {exc}"]
    if metrics.get("status") != "completed":
        reasons.append("metrics status is not completed")
    try:
        history = pd.read_csv(run_dir / "history.csv")
    except Exception as exc:
        reasons.append(f"history.csv unreadable: {exc}")
        history = pd.DataFrame()
    expected_epochs = int(expected_config["training"]["epochs"])
    if len(history) != expected_epochs:
        reasons.append(f"history row count {len(history)} != expected {expected_epochs}")
    if "epoch" not in history or history.empty or int(history["epoch"].max()) != expected_epochs:
        reasons.append("history maximum epoch does not match expected final epoch")
    run = expected_config.get("run", {})
    checks = {
        "dataset": run.get("dataset"),
        "seed": run.get("seed"),
        "depth": run.get("depth"),
        "method": run.get("method"),
        "mode": expected_config.get("phase", {}).get("name"),
    }
    for key, expected in checks.items():
        if expected is None:
            continue
        actual = metrics.get(key) if key != "mode" else metrics.get("phase")
        if actual != expected:
            reasons.append(f"{key} mismatch: {actual!r} != {expected!r}")
    training = expected_config["training"]
    saved_training = metrics.get("training", {})
    if saved_training:
        if saved_training.get("base_shots") != training["base_shots"]:
            reasons.append("base shots mismatch")
        if saved_training.get("intervention_shots") != training["intervention_shots"]:
            reasons.append("intervention shots mismatch")
    elif len(history):
        base = int(training["base_shots"])
        inter = int(training["intervention_shots"])
        shots = set(pd.to_numeric(history.get("current_shots", pd.Series(dtype=float)), errors="coerce").dropna().astype(int))
        if shots and not shots.issubset({base, inter}):
            reasons.append("history current_shots contain unexpected values")
    expected_hash = expected_config.get("config_hash")
    if expected_hash and metrics.get("config_hash") != expected_hash:
        reasons.append("configuration hash mismatch")
    numeric_required = [
        ("test_metrics", "balanced_accuracy"),
        ("validation_metrics", "balanced_accuracy"),
        ("resource_metrics", "cumulative_shots"),
    ]
    for group, key in numeric_required:
        value = metrics.get(group, {}).get(key)
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            reasons.append(f"required numerical metric is missing or NaN: {group}.{key}")
    if len(history):
        for col in ["train_loss", "validation_loss", "gradient_norm"]:
            if col in history and history[col].isna().any():
                reasons.append(f"history contains NaN in {col}")
    return len(reasons) == 0, reasons


class Timer:
    """Small wall-clock timer."""

    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return float(time.perf_counter() - self.start)
