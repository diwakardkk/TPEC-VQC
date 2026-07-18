"""Dataset acquisition, validation, splitting and preprocessing."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import load_iris, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import output_root, project_path
from .utils import write_json


def _validate_binary_frame(df: pd.DataFrame, feature_cols: list[str], expected_rows: int | None = None) -> None:
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(df)}")
    if df[feature_cols].isna().any().any() or df["label"].isna().any():
        raise ValueError("Dataset contains missing values")
    if len(feature_cols) != 2:
        raise ValueError("Exactly two feature columns are required")
    if not all(np.issubdtype(df[col].dtype, np.number) for col in feature_cols):
        raise ValueError("Features must be numerical")
    labels = sorted(df["label"].unique().tolist())
    if labels != [0, 1]:
        raise ValueError(f"Labels must be binary 0/1, found {labels}")
    if (df["label"].value_counts() == 0).any():
        raise ValueError("Both classes must be present")


def prepare_make_circles(cfg: dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Create or load the cached make_circles dataset."""
    spec = cfg["data"]["make_circles"]
    path = project_path(spec["raw_file"])
    if force or not path.exists():
        x, y = make_circles(
            n_samples=spec["n_samples"],
            factor=spec["factor"],
            noise=spec["noise"],
            shuffle=True,
            random_state=spec["random_state"],
        )
        df = pd.DataFrame({"feature_1": x[:, 0], "feature_2": x[:, 1], "label": y.astype(int)})
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)
    _validate_binary_frame(df, ["feature_1", "feature_2"], expected_rows=120)
    return df


def _safe_extract_zip(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise ValueError(f"Unsafe zip member: {member.filename}")
        zf.extractall(dest)


def _download_uci_iris(cfg: dict[str, Any], logger: logging.Logger) -> pd.DataFrame:
    spec = cfg["data"]["iris"]
    zip_path = project_path(spec["zip_file"])
    extract_dir = project_path(spec["extract_dir"])
    if not zip_path.exists():
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(spec["url"], timeout=30)
        response.raise_for_status()
        zip_path.write_bytes(response.content)
    _safe_extract_zip(zip_path, extract_dir)
    candidates = [extract_dir / "iris.data", extract_dir / "bezdekIris.data"]
    data_file = next((p for p in candidates if p.exists()), None)
    if data_file is None:
        found = list(extract_dir.rglob("*.data"))
        data_file = found[0] if found else None
    if data_file is None:
        raise FileNotFoundError("No Iris .data file found in UCI archive")
    logger.info("Loaded Iris data from %s", data_file)
    columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    return pd.read_csv(data_file, header=None, names=columns).dropna(how="all")


def _fallback_sklearn_iris(logger: logging.Logger) -> pd.DataFrame:
    logger.warning("Using sklearn.datasets.load_iris() fallback for Iris")
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    df = df.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )
    return df[["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]]


def prepare_iris(cfg: dict[str, Any], force: bool = False, logger: logging.Logger | None = None) -> pd.DataFrame:
    """Download/process or load the cached binary Iris dataset."""
    logger = logger or logging.getLogger("tpec_vqc")
    path = project_path(cfg["data"]["iris"]["processed_file"])
    if force or not path.exists():
        try:
            raw = _download_uci_iris(cfg, logger)
        except Exception as exc:
            logger.warning("UCI Iris download/read failed: %s", exc)
            raw = _fallback_sklearn_iris(logger)
        species = raw["species"].astype(str).str.replace("Iris-", "", regex=False).str.strip()
        keep = raw.assign(species_clean=species)
        keep = keep[keep["species_clean"].isin(["versicolor", "virginica"])].copy()
        keep["label"] = keep["species_clean"].map({"versicolor": 0, "virginica": 1}).astype(int)
        df = keep[["petal_length", "petal_width", "label"]].reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    df = pd.read_csv(path)
    _validate_binary_frame(df, ["petal_length", "petal_width"], expected_rows=100 if len(df) == 100 else None)
    counts = df["label"].value_counts().to_dict()
    if len(df) == 100 and (counts.get(0) != 50 or counts.get(1) != 50):
        raise ValueError("Iris binary dataset must contain 50 samples from each class")
    return df


def load_dataset(dataset: str, cfg: dict[str, Any], force: bool = False, logger: logging.Logger | None = None) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """Return features, labels, feature names and source frame for a dataset."""
    if dataset == "make_circles":
        df = prepare_make_circles(cfg, force)
        features = ["feature_1", "feature_2"]
    elif dataset == "iris":
        df = prepare_iris(cfg, force, logger)
        features = ["petal_length", "petal_width"]
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return df[features].to_numpy(float), df["label"].to_numpy(int), features, df


def split_indices(dataset: str, y: np.ndarray, seed: int, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Create or load deterministic stratified train/validation/test indices."""
    root = output_root(cfg)
    if cfg.get("phase", {}).get("name") == "development":
        path = root / "runs" / dataset / f"split_seed_{seed}.npz"
    elif cfg.get("phase", {}).get("name") == "final":
        path = root / dataset / "runs" / f"split_seed_{seed}.npz"
    else:
        path = project_path("outputs", dataset, "runs", f"split_seed_{seed}.npz")
    if path.exists():
        loaded = np.load(path)
        return {k: loaded[k] for k in ["train_idx", "validation_idx", "test_idx"]}
    indices = np.arange(len(y))
    train_idx, tmp_idx, y_train, y_tmp = train_test_split(
        indices,
        y,
        train_size=cfg["split"]["train_size"],
        stratify=y,
        random_state=seed,
    )
    val_fraction = cfg["split"]["validation_size"] / (cfg["split"]["validation_size"] + cfg["split"]["test_size"])
    validation_idx, test_idx = train_test_split(
        tmp_idx,
        train_size=val_fraction,
        stratify=y_tmp,
        random_state=seed + 1000,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train_idx=train_idx, validation_idx=validation_idx, test_idx=test_idx)
    return {"train_idx": train_idx, "validation_idx": validation_idx, "test_idx": test_idx}


def preprocess_split(
    x: np.ndarray,
    splits: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fit StandardScaler on training data, clip, and map features to rotation angles."""
    scaler = StandardScaler()
    scaler.fit(x[splits["train_idx"]])
    transformed: dict[str, np.ndarray] = {}
    for key, idx in splits.items():
        clipped = np.clip(scaler.transform(x[idx]), -3.0, 3.0)
        transformed[key] = np.pi * clipped / 3.0
    scaler_info = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "var": scaler.var_.tolist(),
        "n_features_in": int(scaler.n_features_in_),
    }
    return transformed, scaler_info


def prepare_split_bundle(dataset: str, seed: int, cfg: dict[str, Any], force_data: bool = False, logger: logging.Logger | None = None) -> dict[str, Any]:
    """Load data and return preprocessed arrays and reproducibility metadata."""
    x, y, features, frame = load_dataset(dataset, cfg, force_data, logger)
    splits = split_indices(dataset, y, seed, cfg)
    x_parts, scaler_info = preprocess_split(x, splits)
    bundle = {
        "dataset": dataset,
        "features": features,
        "frame": frame,
        "x_train": x_parts["train_idx"],
        "y_train": y[splits["train_idx"]],
        "x_validation": x_parts["validation_idx"],
        "y_validation": y[splits["validation_idx"]],
        "x_test": x_parts["test_idx"],
        "y_test": y[splits["test_idx"]],
        "splits": splits,
        "scaler": scaler_info,
    }
    return bundle


def save_scaler(path: str | Path, scaler_info: dict[str, Any]) -> None:
    """Save scaler parameters."""
    write_json(path, scaler_info)
