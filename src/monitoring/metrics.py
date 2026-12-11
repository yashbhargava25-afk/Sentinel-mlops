"""Prometheus metrics registry and latency percentile tracker."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

PROMETHEUS_REGISTRY = CollectorRegistry()

REQUEST_COUNT = Counter(
    "mlpipe_requests_total",
    "Total HTTP requests handled by the serving API",
    ["endpoint", "method", "status"],
    registry=PROMETHEUS_REGISTRY,
)

INFERENCE_LATENCY = Histogram(
    "mlpipe_inference_latency_seconds",
    "Model inference latency in seconds",
    ["model_alias", "endpoint"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=PROMETHEUS_REGISTRY,
)

PREDICTION_ERRORS = Counter(
    "mlpipe_prediction_errors_total",
    "Total prediction errors",
    ["reason"],
    registry=PROMETHEUS_REGISTRY,
)

OOD_REQUESTS = Counter(
    "mlpipe_ood_requests_total",
    "Total requests flagged as out-of-distribution",
    registry=PROMETHEUS_REGISTRY,
)

MAX_PSI_GAUGE = Gauge(
    "mlpipe_max_psi_score",
    "Latest observed maximum feature PSI score",
    registry=PROMETHEUS_REGISTRY,
)

PREDICTION_DRIFT_PSI_GAUGE = Gauge(
    "mlpipe_prediction_drift_psi",
    "Latest observed prediction score PSI",
    registry=PROMETHEUS_REGISTRY,
)

RETRAIN_TRIGGERS = Counter(
    "mlpipe_retrain_triggers_total",
    "Total automated retraining triggers fired due to drift",
    registry=PROMETHEUS_REGISTRY,
)

ACTIVE_MODEL_INFO = Gauge(
    "mlpipe_active_model_info",
    "Active model version metadata (1 = active)",
    ["alias", "version", "estimator"],
    registry=PROMETHEUS_REGISTRY,
)


class LatencyTracker:
    """Thread-safe sliding window of recent latencies (ms) and error counts."""

    def __init__(self, maxlen: int = 1000):
        self._latencies: deque[float] = deque(maxlen=maxlen)
        self._total = 0
        self._errors = 0
        self._lock = threading.Lock()

    def record(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self._total += 1
            if error:
                self._errors += 1
            self._latencies.append(float(latency_ms))

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            arr = np.asarray(self._latencies, dtype=float)
            p50 = float(np.percentile(arr, 50)) if arr.size > 0 else 0.0
            p95 = float(np.percentile(arr, 95)) if arr.size > 0 else 0.0
            err_rate = float(self._errors / self._total) if self._total > 0 else 0.0
            return {
                "total_predictions": int(self._total),
                "error_count": int(self._errors),
                "error_rate": round(err_rate, 4),
                "p50_latency_ms": round(p50, 3),
                "p95_latency_ms": round(p95, 3),
            }


LATENCY_TRACKER = LatencyTracker()


def render_metrics() -> bytes:
    return generate_latest(PROMETHEUS_REGISTRY)
