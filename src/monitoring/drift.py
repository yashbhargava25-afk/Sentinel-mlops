"""Multi-metric drift detection: numeric PSI/KS, categorical Chi-Square/JS, and Prediction Drift."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chisquare, ks_2samp

from mlpipe.config import get_settings


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    severity: str  # "none" | "moderate" | "significant"
    ks_drift: bool


@dataclass
class CategoricalDrift:
    feature: str
    chi2_statistic: float
    chi2_pvalue: float
    js_divergence: float
    drift_detected: bool
    expected_dist: dict[str, float] = field(default_factory=dict)
    actual_dist: dict[str, float] = field(default_factory=dict)


@dataclass
class PredictionDrift:
    psi: float
    ks_statistic: float
    ks_pvalue: float
    drift_detected: bool
    expected_mean: float | None = None
    actual_mean: float | None = None


@dataclass
class DriftReport:
    drift_detected: bool
    severe_drift: bool
    recommended_action: str  # "none" | "investigate" | "retrain"
    n_samples: int
    n_features_drifted: int
    max_psi: float
    min_ks_pvalue: float
    max_js_divergence: float
    features: list[FeatureDrift]
    categorical_features: list[CategoricalDrift] = field(default_factory=list)
    prediction_drift: PredictionDrift | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _severity(psi: float, moderate: float, significant: float) -> str:
    if psi >= significant:
        return "significant"
    if psi >= moderate:
        return "moderate"
    return "none"


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """NaN-safe PSI between an expected and actual 1-D distribution."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if exp.size < 2 or act.size < 1:
        return 0.0

    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if edges.size < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, None)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (squared JS distance in [0, ln(2)] or base-2 [0, 1])."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_arr = np.clip(p_arr, 1e-8, None)
    q_arr = np.clip(q_arr, 1e-8, None)
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    dist = float(jensenshannon(p_arr, q_arr, base=2))
    return float(dist * dist)


def detect_drift(
    baseline: dict[str, Any],
    new_batch: pd.DataFrame,
    predicted_scores: np.ndarray | list[float] | None = None,
    n_bins: int | None = None,
) -> DriftReport:
    """Run multi-dimensional drift checks across numeric, categorical, and output scores."""
    mcfg = get_settings().monitoring
    bins = n_bins or mcfg.n_bins

    numeric_ref: dict[str, list[float]] = baseline["numeric"] if "numeric" in baseline else baseline
    cat_ref: dict[str, dict[str, float]] = baseline.get("categorical", {})
    score_ref: list[float] = baseline.get("prediction_scores", [])

    features: list[FeatureDrift] = []
    for feat, ref_list in numeric_ref.items():
        if feat not in new_batch.columns:
            continue
        ref_arr = np.asarray(ref_list, dtype=float)
        ref_arr = ref_arr[np.isfinite(ref_arr)]
        act_arr = pd.to_numeric(new_batch[feat], errors="coerce").dropna().to_numpy(dtype=float)
        if ref_arr.size < 2 or act_arr.size < 2:
            continue

        psi = population_stability_index(ref_arr, act_arr, n_bins=bins)
        ks_res = ks_2samp(ref_arr, act_arr)
        ks_stat = float(ks_res.statistic)
        ks_p = float(ks_res.pvalue)
        sev = _severity(psi, mcfg.psi_moderate_threshold, mcfg.psi_significant_threshold)
        features.append(
            FeatureDrift(
                feature=feat,
                psi=round(psi, 6),
                ks_statistic=round(ks_stat, 6),
                ks_pvalue=round(ks_p, 6),
                severity=sev,
                ks_drift=bool(ks_p < mcfg.ks_alpha and psi >= mcfg.psi_moderate_threshold),
            )
        )

    cat_drifts: list[CategoricalDrift] = []
    for feat, exp_props in cat_ref.items():
        if feat not in new_batch.columns or len(new_batch) == 0:
            continue
        series = new_batch[feat].dropna().astype(str)
        if len(series) == 0:
            continue
        act_counts_map = series.value_counts().to_dict()
        categories = sorted(set(exp_props.keys()) | set(act_counts_map.keys()))
        total_act = float(len(series))

        exp_p = np.array([max(exp_props.get(c, 0.0), 1e-6) for c in categories], dtype=float)
        exp_p = exp_p / exp_p.sum()
        act_c = np.array([float(act_counts_map.get(c, 0)) for c in categories], dtype=float)
        act_p = np.clip(act_c / max(total_act, 1.0), 1e-6, None)
        act_p = act_p / act_p.sum()

        # Chi-square against expected counts (smoothed to avoid 0 expected)
        f_exp = np.maximum(exp_p * total_act, 1e-3)
        f_obs = act_c
        # Scale f_exp so sums match exactly as required by scipy.stats.chisquare
        f_exp = f_exp * (f_obs.sum() / f_exp.sum())
        chi_res = chisquare(f_obs=f_obs, f_exp=f_exp)
        js_div = jensen_shannon_divergence(exp_p, act_p)
        cat_drifted = bool(js_div >= mcfg.js_threshold or float(chi_res.pvalue) < mcfg.ks_alpha)

        cat_drifts.append(
            CategoricalDrift(
                feature=feat,
                chi2_statistic=round(float(chi_res.statistic), 6),
                chi2_pvalue=round(float(chi_res.pvalue), 6),
                js_divergence=round(js_div, 6),
                drift_detected=cat_drifted,
                expected_dist={c: round(float(exp_props.get(c, 0.0)), 4) for c in categories},
                actual_dist={
                    c: round(float(act_counts_map.get(c, 0) / total_act), 4) for c in categories
                },
            )
        )

    pred_drift: PredictionDrift | None = None
    if predicted_scores is not None and len(score_ref) >= 10:
        act_scores = np.asarray(predicted_scores, dtype=float)
        act_scores = act_scores[np.isfinite(act_scores)]
        ref_scores = np.asarray(score_ref, dtype=float)
        ref_scores = ref_scores[np.isfinite(ref_scores)]
        if act_scores.size >= 5 and ref_scores.size >= 10:
            p_psi = population_stability_index(ref_scores, act_scores, n_bins=bins)
            p_ks = ks_2samp(ref_scores, act_scores)
            pred_drift = PredictionDrift(
                psi=round(p_psi, 6),
                ks_statistic=round(float(p_ks.statistic), 6),
                ks_pvalue=round(float(p_ks.pvalue), 6),
                drift_detected=bool(p_psi >= mcfg.prediction_psi_threshold),
                expected_mean=round(float(np.mean(ref_scores)), 4),
                actual_mean=round(float(np.mean(act_scores)), 4),
            )

    drifted_numeric = [f for f in features if f.severity != "none" or f.ks_drift]
    significant_numeric = [f for f in features if f.severity == "significant"]
    drifted_cat = [c for c in cat_drifts if c.drift_detected]

    max_psi = max((f.psi for f in features), default=0.0)
    min_ks_pvalue = min((f.ks_pvalue for f in features), default=1.0)
    max_js = max((c.js_divergence for c in cat_drifts), default=0.0)

    drift_detected = bool(
        drifted_numeric or drifted_cat or (pred_drift is not None and pred_drift.drift_detected)
    )
    severe_drift = bool(
        significant_numeric or (pred_drift is not None and pred_drift.drift_detected)
    )
    if severe_drift:
        action = "retrain"
    elif drift_detected:
        action = "investigate"
    else:
        action = "none"

    return DriftReport(
        drift_detected=drift_detected,
        severe_drift=severe_drift,
        recommended_action=action,
        n_samples=int(len(new_batch)),
        n_features_drifted=len(drifted_numeric) + len(drifted_cat),
        max_psi=round(max_psi, 6),
        min_ks_pvalue=round(min_ks_pvalue, 6),
        max_js_divergence=round(max_js, 6),
        features=features,
        categorical_features=cat_drifts,
        prediction_drift=pred_drift,
    )
