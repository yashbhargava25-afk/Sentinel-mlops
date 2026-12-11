"""Shared pytest fixtures redirecting all pipeline I/O into a throwaway temp workspace."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def workspace_dir(tmp_path_factory) -> Path:
    workdir = tmp_path_factory.mktemp("sentinel_mlops_work")
    os.environ["MLPIPE_APP_DIR"] = str(workdir)
    os.environ["MLPIPE_DATA_DIR"] = str(workdir / "data")
    os.environ["MLPIPE_MODELS_DIR"] = str(workdir / "models")
    os.environ["MLPIPE_TRACKING_DIR"] = str(workdir / "artifacts" / "tracking")
    os.environ["MLPIPE_ARTIFACTS_DIR"] = str(workdir / "artifacts")
    os.environ["MLPIPE_INFERENCE_STORE_PATH"] = str(workdir / "artifacts" / "inference_store.db")
    os.environ["MLPIPE_AUDIT_LOG_PATH"] = str(workdir / "artifacts" / "security_audit.jsonl")
    os.environ["MLPIPE_DRIFT_ALERTS_PATH"] = str(workdir / "artifacts" / "drift_alerts.jsonl")
    os.environ["MLPIPE_N_SAMPLES"] = "1200"
    os.environ["MLPIPE_AUTH_ENABLED"] = "true"

    from mlpipe.config import reload_settings

    cfg = reload_settings()
    cfg.ensure_dirs()
    return workdir


@pytest.fixture(scope="session")
def trained(workspace_dir):
    """Run closed-loop training once in the isolated temp workspace."""
    from training.train import run_training

    summary = run_training(n_trials_override=2, verbose=False)
    from serving.api import get_registry_cache

    get_registry_cache().reload()
    return summary
