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

from .config import project_path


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


def run_folder(dataset: str, depth: int, seed: int, method: str) -> Path:
    """Return the run output directory for one experiment."""
    return project_path("outputs", dataset, "runs", f"depth_{depth}", f"seed_{seed}", method)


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


class Timer:
    """Small wall-clock timer."""

    def __init__(self) -> None:
        self.start = time.perf_counter()

    def elapsed(self) -> float:
        return float(time.perf_counter() - self.start)

