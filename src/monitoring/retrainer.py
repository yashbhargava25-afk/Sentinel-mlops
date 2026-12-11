"""Automated drift-triggered retraining workflow and alert logger."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import httpx
import pandas as pd

from data.generator import generate_labeled_production_batch, load_dataset
from mlpipe.config import get_settings
from security.audit import get_audit_logger

from .baseline import load_baseline
from .drift import DriftReport, detect_drift
from .metrics import MAX_PSI_GAUGE, PREDICTION_DRIFT_PSI_GAUGE, RETRAIN_TRIGGERS


def _append_alert(alert: dict[str, Any]) -> None:
    path = get_settings().paths.drift_alerts_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(alert, sort_keys=True) + "\n")


def get_recent_alerts(limit: int = 20) -> list[dict[str, Any]]:
    path = get_settings().paths.drift_alerts_path
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(out))


def evaluate_and_trigger_retrain(
    new_batch: pd.DataFrame,
    predicted_scores: list[float] | None = None,
    baseline_path=None,
    force_retrain: bool = False,
    actor: str = "drift-monitor",
) -> dict[str, Any]:
    """Evaluate drift on a batch and automatically trigger retraining on severe drift."""
    cfg = get_settings()
    baseline = load_baseline(baseline_path)
    report: DriftReport = detect_drift(
        baseline,
        new_batch,
        predicted_scores=predicted_scores,
    )

    MAX_PSI_GAUGE.set(report.max_psi)
    if report.prediction_drift is not None:
        PREDICTION_DRIFT_PSI_GAUGE.set(report.prediction_drift.psi)

    should_retrain = force_retrain or (cfg.monitoring.retrain_on_drift and report.severe_drift)
    retrain_summary: dict[str, Any] | None = None
    webhook_status: str | None = None

    if should_retrain:
        RETRAIN_TRIGGERS.inc()
        # Combine fresh reference + newly labeled production data
        ref_df = load_dataset()
        prod_df = generate_labeled_production_batch(n_samples=max(400, len(new_batch) // 2))
        combined = pd.concat([ref_df, prod_df], ignore_index=True)

        from training.train import run_training

        retrain_summary = run_training(df=combined, verbose=False)

        if cfg.retrain_webhook_url:
            try:
                resp = httpx.post(
                    cfg.retrain_webhook_url,
                    json={"event": "drift_retrain", "max_psi": report.max_psi},
                    timeout=5.0,
                )
                webhook_status = f"http_{resp.status_code}"
            except Exception as exc:
                webhook_status = f"error:{exc}"

        alert = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "trigger": "forced" if force_retrain else "severe_drift",
            "max_psi": report.max_psi,
            "min_ks_pvalue": report.min_ks_pvalue,
            "max_js_divergence": report.max_js_divergence,
            "prediction_drift_psi": (
                report.prediction_drift.psi if report.prediction_drift else None
            ),
            "retrained_version": retrain_summary.get("challenger_version"),
            "promoted_to_champion": retrain_summary.get("promoted_to_champion"),
            "webhook_status": webhook_status,
        }
        _append_alert(alert)
        get_audit_logger().log_event(
            "DRIFT_RETRAIN_TRIGGERED",
            actor=actor,
            role="system",
            outcome="triggered",
            details=alert,
        )

    return {
        "drift_report": report.to_dict(),
        "retrain_triggered": should_retrain,
        "retrain_summary": retrain_summary,
        "webhook_status": webhook_status,
    }
