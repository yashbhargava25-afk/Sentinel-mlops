"""Multi-metric drift detection (PSI, KS, Chi2/JS, Prediction Drift) & auto-retrain tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.generator import generate_dataset, generate_shifted_dataset
from monitoring.baseline import compute_baseline
from monitoring.drift import detect_drift, population_stability_index
from monitoring.retrainer import evaluate_and_trigger_retrain, get_recent_alerts


def test_psi_near_zero_for_same_distribution(workspace_dir):
    rng = np.random.default_rng(0)
    ref = rng.normal(size=3000)
    same = rng.normal(size=3000)
    assert population_stability_index(ref, same) < 0.1


def test_detect_drift_flags_numeric_categorical_and_prediction_shift(workspace_dir):
    ref_df = generate_dataset(n_samples=800, seed=11)
    rng = np.random.default_rng(11)
    ref_scores = rng.uniform(0.1, 0.4, size=len(ref_df))
    baseline = compute_baseline(ref_df, prediction_scores=ref_scores)

    shifted_df = generate_shifted_dataset(n_samples=400, shift=4.0, scale=1.4, seed=22)
    shifted_scores = rng.uniform(0.7, 0.99, size=len(shifted_df))

    report = detect_drift(baseline, shifted_df, predicted_scores=shifted_scores)
    assert report.drift_detected is True
    assert report.severe_drift is True
    assert report.recommended_action == "retrain"
    assert report.max_psi >= 0.25
    assert report.min_ks_pvalue < 0.05
    assert report.max_js_divergence >= 0.10
    assert report.prediction_drift is not None
    assert report.prediction_drift.drift_detected is True


def test_clean_batch_not_flagged(workspace_dir):
    df = generate_dataset(n_samples=2000, seed=12)
    rng = np.random.default_rng(12)
    scores = rng.uniform(0.2, 0.8, size=len(df))
    baseline = compute_baseline(df.iloc[:1000], prediction_scores=scores[:1000])
    clean = pd.DataFrame(df.iloc[1000:])

    report = detect_drift(baseline, clean, predicted_scores=scores[1000:])
    assert report.severe_drift is False
    assert report.recommended_action == "none"


def test_automated_retrain_trigger_on_severe_drift(trained):
    shifted = generate_shifted_dataset(n_samples=300, shift=4.5, scale=1.5, seed=888)
    scores = [0.95] * len(shifted)
    res = evaluate_and_trigger_retrain(
        new_batch=shifted,
        predicted_scores=scores,
        actor="test-monitor",
    )
    assert res["retrain_triggered"] is True
    assert res["retrain_summary"] is not None
    alerts = get_recent_alerts(limit=5)
    assert len(alerts) >= 1
    assert alerts[0]["trigger"] == "severe_drift"
