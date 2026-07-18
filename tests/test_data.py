from __future__ import annotations

import numpy as np

from src.config import load_config
from src.data import prepare_make_circles, preprocess_split, split_indices


def test_make_circles_shape_and_binary_labels() -> None:
    cfg = load_config()
    df = prepare_make_circles(cfg, force=False)
    assert df.shape == (120, 3)
    assert sorted(df["label"].unique().tolist()) == [0, 1]
    assert not df.isna().any().any()


def test_stratified_split_sizes() -> None:
    cfg = load_config()
    df = prepare_make_circles(cfg, force=False)
    y = df["label"].to_numpy()
    splits = split_indices("make_circles", y, seed=11, cfg=cfg)
    assert len(splits["train_idx"]) == 72
    assert len(splits["validation_idx"]) == 24
    assert len(splits["test_idx"]) == 24
    for key in ["train_idx", "validation_idx", "test_idx"]:
        assert set(np.unique(y[splits[key]])) == {0, 1}


def test_preprocessing_fits_training_only() -> None:
    x = np.array([[0.0, 0.0], [1.0, 1.0], [100.0, 100.0], [101.0, 101.0]])
    splits = {"train_idx": np.array([0, 1]), "validation_idx": np.array([2]), "test_idx": np.array([3])}
    transformed, scaler = preprocess_split(x, splits)
    assert np.allclose(scaler["mean"], [0.5, 0.5])
    assert np.all(transformed["validation_idx"] <= np.pi)
    assert np.all(transformed["validation_idx"] >= -np.pi)

