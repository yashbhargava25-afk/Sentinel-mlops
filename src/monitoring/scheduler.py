"""Standalone drift monitoring scheduler service for Docker Compose."""

from __future__ import annotations

import logging
import os
import time

import httpx

from mlpipe.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] drift-scheduler: %(message)s",
)
logger = logging.getLogger(__name__)


def run_scheduler_loop(max_iterations: int | None = None) -> None:
    cfg = get_settings()
    api_url = os.environ.get("MLPIPE_API_URL", f"http://localhost:{cfg.serving.port}")
    interval = cfg.monitoring.drift_check_interval_seconds
    headers = {cfg.security.api_key_header: cfg.security.admin_api_key}

    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        iteration += 1
        try:
            resp = httpx.get(f"{api_url}/api/v1/monitor/report", headers=headers, timeout=10.0)
            if resp.status_code == 200:
                payload = resp.json()
                report = payload.get("drift_report", {})
                logger.info(
                    "Drift poll #%d: samples=%s max_psi=%s action=%s",
                    iteration,
                    report.get("n_samples"),
                    report.get("max_psi"),
                    report.get("recommended_action"),
                )
                if report.get("severe_drift") and cfg.monitoring.retrain_on_drift:
                    logger.warning("Severe drift detected! Triggering automated retrain.")
                    r2 = httpx.post(
                        f"{api_url}/api/v1/drift/retrain",
                        headers=headers,
                        json={"force": False},
                        timeout=120.0,
                    )
                    logger.info("Retrain endpoint response: %s", r2.status_code)
            else:
                logger.warning("Monitor report returned HTTP %s", resp.status_code)
        except Exception as exc:
            logger.warning("Drift poll failed: %s", exc)

        if max_iterations is not None and iteration >= max_iterations:
            break
        time.sleep(interval)


def main() -> None:
    run_scheduler_loop()


if __name__ == "__main__":
    main()
