"""Reproducible dataset generation, loading, splitting, and shift simulation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from mlpipe.config import get_settings


def generate_dataset(
    n_samples: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Create a reproducible binary classification dataset with learnable signal."""
    cfg = get_settings()
    n_samples = n_samples or cfg.data.n_samples
    seed = cfg.app.random_seed if seed is None else seed

    numeric_features = cfg.data.numeric_features
    segments = cfg.data.segments
    target = cfg.data.target

    X, y = make_classification(
        n_samples=n_samples,
        n_features=len(numeric_features),
        n_informative=max(2, len(numeric_features) - 2),
        n_redundant=1 if len(numeric_features) >= 4 else 0,
        n_clusters_per_class=2,
        weights=[0.6, 0.4],
        flip_y=0.03,
        class_sep=1.1,
        random_state=seed,
    )

    df = pd.DataFrame(X, columns=numeric_features)
    df[target] = y.astype(int)

    rng = np.random.default_rng(seed)
    p_pos = np.array([0.40, 0.30, 0.20, 0.10])
    p_neg = np.array([0.10, 0.20, 0.30, 0.40])
    p_pos = p_pos[: len(segments)] / p_pos[: len(segments)].sum()
    p_neg = p_neg[: len(segments)] / p_neg[: len(segments)].sum()

    segment = np.empty(n_samples, dtype=object)
    for i, label in enumerate(y):
        probs = p_pos if label == 1 else p_neg
        segment[i] = rng.choice(segments, p=probs)
    df[cfg.data.categorical_features[0]] = segment

    return df[cfg.data.features + [target]]


def load_dataset(path: Path | None = None, regenerate: bool = False) -> pd.DataFrame:
    """Load the dataset CSV, generating it deterministically on first use."""
    cfg = get_settings()
    path = path or cfg.dataset_path
    if regenerate or not path.exists():
        cfg.ensure_dirs()
        df = generate_dataset()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df
    return pd.read_csv(path)


def split_dataset(
    df: pd.DataFrame,
    test_size: float | None = None,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Deterministic stratified train/test split."""
    cfg = get_settings()
    test_size = cfg.data.test_size if test_size is None else test_size
    seed = cfg.app.random_seed if seed is None else seed

    X = df[cfg.data.features]
    y = df[cfg.data.target]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def generate_shifted_dataset(
    n_samples: int = 500,
    shift: float = 3.5,
    scale: float = 1.3,
    seed: int = 999,
) -> pd.DataFrame:
    """Generate a drifted feature batch for monitoring tests and demos."""
    cfg = get_settings()
    df = generate_dataset(n_samples=n_samples, seed=seed).copy()
    for col in cfg.data.numeric_features:
        df[col] = df[col] * scale + shift
    # Skew categorical segment heavily toward D
    rng = np.random.default_rng(seed)
    segments = cfg.data.segments
    probs = np.array([0.05, 0.05, 0.15, 0.75])
    probs = probs[: len(segments)] / probs[: len(segments)].sum()
    df[cfg.data.categorical_features[0]] = rng.choice(segments, size=len(df), p=probs)
    return df


def generate_labeled_production_batch(
    n_samples: int = 600,
    seed: int = 2026,
) -> pd.DataFrame:
    """Simulate newly labeled production data combined in closed-loop retraining."""
    return generate_dataset(n_samples=n_samples, seed=seed)
