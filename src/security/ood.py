"""Out-of-Distribution (OOD) and adversarial input perturbation detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline


@dataclass
class OODResult:
    is_ood: bool
    ood_score: float
    z_max: float


class OODDetector:
    """Isolation Forest + z-score envelope fitted on clean preprocessed training features."""

    def __init__(self, contamination: float = 0.02, random_state: int = 42):
        self.contamination = contamination
        self.random_state = random_state
        self.iso = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )
        self.numeric_means_: np.ndarray | None = None
        self.numeric_stds_: np.ndarray | None = None
        self.numeric_features_: list[str] = []

    def fit(
        self, pipeline: Pipeline, X_train: pd.DataFrame, numeric_features: list[str]
    ) -> OODDetector:
        self.numeric_features_ = list(numeric_features)
        num = X_train[self.numeric_features_].to_numpy(dtype=float)
        self.numeric_means_ = np.nanmean(num, axis=0)
        self.numeric_stds_ = np.maximum(np.nanstd(num, axis=0), 1e-6)

        X_proc = self._transform_for_ood(pipeline, X_train)
        self.iso.fit(X_proc)
        return self

    @staticmethod
    def _transform_for_ood(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
        pre = pipeline.named_steps.get("preprocess")
        mat = pre.transform(X) if pre is not None else X.to_numpy(dtype=float)
        return mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat, dtype=float)

    def score_batch(self, pipeline: Pipeline, X: pd.DataFrame) -> list[OODResult]:
        X_proc = self._transform_for_ood(pipeline, X)
        iso_preds = self.iso.predict(X_proc)  # -1 = outlier, 1 = inlier
        decision_scores = self.iso.decision_function(X_proc)

        if self.numeric_means_ is not None and self.numeric_stds_ is not None:
            num = X[self.numeric_features_].to_numpy(dtype=float)
            z = np.abs((num - self.numeric_means_) / self.numeric_stds_)
            z_max_arr = np.max(z, axis=1)
        else:
            z_max_arr = np.zeros(len(X), dtype=float)

        results: list[OODResult] = []
        for pred, dscore, z_max in zip(iso_preds, decision_scores, z_max_arr, strict=True):
            # Flag OOD if IsolationForest rejects OR extreme z-score perturbation (> 5 sigma)
            is_ood = bool(pred == -1 or z_max > 5.0)
            # Higher ood_score = more anomalous (invert decision_function)
            ood_score = float(round(-dscore + max(0.0, (z_max - 3.0) * 0.05), 6))
            results.append(
                OODResult(is_ood=is_ood, ood_score=ood_score, z_max=float(round(z_max, 4)))
            )
        return results

    def apply_confidence_penalty(self, raw_prob: float, is_ood: bool, penalty: float) -> float:
        """Pull probability toward 0.5 uncertainty when an input is flagged OOD."""
        if not is_ood:
            return raw_prob
        penalty = max(0.0, min(1.0, penalty))
        return float(0.5 + (raw_prob - 0.5) * (1.0 - penalty))

    def to_metadata(self) -> dict[str, Any]:
        return {
            "contamination": self.contamination,
            "numeric_features": self.numeric_features_,
        }
