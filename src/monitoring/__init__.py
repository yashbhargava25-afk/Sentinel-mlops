"""Multi-dimensional drift detection, Prometheus metrics, and closed-loop retraining."""

from .baseline import compute_baseline, load_baseline, save_baseline
from .drift import (
    CategoricalDrift,
    DriftReport,
    FeatureDrift,
    PredictionDrift,
    detect_drift,
    jensen_shannon_divergence,
    population_stability_index,
)
from .metrics import (
    LATENCY_TRACKER,
    PROMETHEUS_REGISTRY,
    render_metrics,
)
from .retrainer import evaluate_and_trigger_retrain, get_recent_alerts

__all__ = [
    "CategoricalDrift",
    "DriftReport",
    "FeatureDrift",
    "LATENCY_TRACKER",
    "PROMETHEUS_REGISTRY",
    "PredictionDrift",
    "compute_baseline",
    "detect_drift",
    "evaluate_and_trigger_retrain",
    "get_recent_alerts",
    "jensen_shannon_divergence",
    "load_baseline",
    "population_stability_index",
    "render_metrics",
    "save_baseline",
]
