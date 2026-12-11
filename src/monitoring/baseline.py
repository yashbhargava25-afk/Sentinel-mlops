"""Reference baseline capture and persistence (version-scoped and global)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlpipe.config import get_settings

BASELINE_FILENAME = "baseline.json"


def compute_baseline(
    df: pd.DataFrame,
    prediction_scores: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Capture numeric samples, categorical proportions, and holdout score baseline."""
    cfg = get_settings().data
    numeric = {
        f: pd.to_numeric(df[f], errors="coerce").dropna().astype(float).tolist()
        for f in cfg.numeric_features
        if f in df.columns
    }
    categorical: dict[str, dict[str, float]] = {}
    for cat in cfg.categorical_features:
        if cat in df.columns:
            counts = df[cat].astype(str).value_counts(normalize=True).to_dict()
            categorical[cat] = {str(k): float(v) for k, v in counts.items()}

    scores_list = (
        [float(x) for x in np.asarray(prediction_scores, dtype=float) if np.isfinite(x)]
        if prediction_scores is not None
        else []
    )
    return {
        "numeric": numeric,
        "categorical": categorical,
        "prediction_scores": scores_list,
    }


def save_baseline(
    df: pd.DataFrame,
    path: Path | None = None,
    prediction_scores: np.ndarray | list[float] | None = None,
) -> Path:
    cfg = get_settings()
    path = path or (cfg.paths.models_dir / BASELINE_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = compute_baseline(df, prediction_scores=prediction_scores)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_baseline(path: Path | None = None) -> dict[str, Any]:
    cfg = get_settings()
    path = path or (cfg.paths.models_dir / BASELINE_FILENAME)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # Backwards compatibility if a plain {feature: [...]} dict was passed
    if "numeric" not in data:
        return {"numeric": data, "categorical": {}, "prediction_scores": []}
    return data
