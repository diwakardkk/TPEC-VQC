"""Configuration and project-path helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "experiment_config.yaml"
PHASE_CONFIGS = {
    "pilot_original": PROJECT_ROOT / "config" / "pilot_original_config.yaml",
    "development": PROJECT_ROOT / "config" / "development_config.yaml",
    "final": PROJECT_ROOT / "config" / "final_config.yaml",
    "diagnostic": PROJECT_ROOT / "config" / "final_config.yaml",
}


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML experiment configuration."""
    with Path(path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_project_root"] = str(PROJECT_ROOT)
    cfg["config_hash"] = config_hash(cfg)
    return cfg


def load_phase_config(phase: str) -> dict[str, Any]:
    """Load a phase-specific frozen configuration."""
    return load_config(PHASE_CONFIGS.get(phase, CONFIG_PATH))


def project_path(*parts: str | Path) -> Path:
    """Return a path inside the project root."""
    return PROJECT_ROOT.joinpath(*map(str, parts))


def output_root(cfg: dict[str, Any] | None = None) -> Path:
    """Return the configured output root."""
    if cfg is None:
        return project_path("outputs")
    rel = cfg.get("phase", {}).get("output_root", cfg.get("project", {}).get("output_dir", "outputs"))
    return project_path(rel)


def config_hash(cfg: dict[str, Any]) -> str:
    """Return a stable SHA-256 hash of the resolved scientific configuration."""
    excluded = {"config_hash", "_project_root", "selected_device", "run", "runtime_overrides"}
    payload = {k: v for k, v in cfg.items() if k not in excluded}
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
        "outputs/pilot_original",
        "outputs/development/runs",
        "outputs/development/trajectories",
        "outputs/development/calibration",
        "outputs/development/tables",
        "outputs/development/figures",
        "outputs/development/logs",
        "outputs/final/make_circles/runs",
        "outputs/final/make_circles/tables",
        "outputs/final/make_circles/figures",
        "outputs/final/make_circles/models",
        "outputs/final/make_circles/logs",
        "outputs/final/iris/runs",
        "outputs/final/iris/tables",
        "outputs/final/iris/figures",
        "outputs/final/iris/models",
        "outputs/final/iris/logs",
        "outputs/final/combined/tables",
        "outputs/final/combined/figures",
        "outputs/final/combined/statistics",
        "outputs/final/combined/logs",
        "outputs/diagnostics/exact_vs_finite",
    ]
    for rel in required:
        project_path(rel).mkdir(parents=True, exist_ok=True)
