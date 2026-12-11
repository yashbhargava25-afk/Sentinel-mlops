"""Feature transform: fit/transform shape and standardisation."""

from __future__ import annotations

import numpy as np

from data.generator import generate_dataset
from mlpipe.config import get_settings
from training.features import build_preprocessor


def test_preprocessor_output_shape(workspace_dir):
    cfg = get_settings().data
    df = generate_dataset(n_samples=300, seed=5)
    pre = build_preprocessor()
    out = pre.fit_transform(df)
    expected_cols = len(cfg.numeric_features) + len(set(df["segment"]))
    assert out.shape == (300, expected_cols)


def test_numeric_features_are_standardised(workspace_dir):
    cfg = get_settings().data
    df = generate_dataset(n_samples=500, seed=6)
    pre = build_preprocessor()
    out = pre.fit_transform(df)
    numeric_block = out[:, : len(cfg.numeric_features)]
    assert np.allclose(numeric_block.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(numeric_block.std(axis=0), 1, atol=1e-6)
