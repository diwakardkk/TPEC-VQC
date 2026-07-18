"""Configuration and project-path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML experiment configuration."""
    with Path(path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_project_root"] = str(PROJECT_ROOT)
    return cfg


def project_path(*parts: str | Path) -> Path:
    """Return a path inside the project root."""
    return PROJECT_ROOT.joinpath(*map(str, parts))


def ensure_project_structure() -> None:
    """Create required result and data directories."""
    required = [
        "data/raw",
        "data/processed",
        "outputs/make_circles/runs",
        "outputs/make_circles/tables",
        "outputs/make_circles/figures",
        "outputs/make_circles/models",
        "outputs/make_circles/logs",
        "outputs/iris/runs",
        "outputs/iris/tables",
        "outputs/iris/figures",
        "outputs/iris/models",
        "outputs/iris/logs",
        "outputs/combined/tables",
        "outputs/combined/figures",
        "outputs/combined/logs",
    ]
    for rel in required:
        project_path(rel).mkdir(parents=True, exist_ok=True)

