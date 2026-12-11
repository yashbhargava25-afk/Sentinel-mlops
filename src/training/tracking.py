"""MLflow 3.x experiment tracking with nested runs, signatures, and artifact logging."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from mlpipe.config import get_settings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def configure_mlflow() -> mlflow.MlflowClient:
    """Configure MLflow tracking URI and ensure experiment exists with explicit artifact root."""
    cfg = get_settings()
    cfg.ensure_dirs()
    tracking_uri = cfg.resolved_tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)

    exp_name = cfg.training.experiment_name
    exp = client.get_experiment_by_name(exp_name)
    if exp is None:
        # Use explicit artifact_location under tracking_dir for local SQLite runs
        if tracking_uri.startswith("sqlite:///"):
            client.create_experiment(exp_name, artifact_location=cfg.resolved_artifact_root)
        else:
            client.create_experiment(exp_name)
    mlflow.set_experiment(exp_name)
    return client


@contextmanager
def start_run(
    run_name: str | None = None, nested: bool = False, tags: dict[str, str] | None = None
):
    configure_mlflow()
    with mlflow.start_run(run_name=run_name, nested=nested, tags=tags) as run:
        yield run


def log_model_with_signature(
    pipeline: Any,
    X_sample,
    registered_model_name: str | None = None,
    name: str = "model",
) -> Any:
    """Log sklearn Pipeline with inferred input/output signature and input example."""
    sample = X_sample.iloc[: min(5, len(X_sample))].copy()
    proba = pipeline.predict_proba(sample)
    signature = infer_signature(sample, proba)
    return mlflow.sklearn.log_model(
        sk_model=pipeline,
        name=name,
        signature=signature,
        input_example=sample,
        registered_model_name=registered_model_name,
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )


def log_artifacts_dir(paths: list[Path], artifact_path: str | None = None) -> None:
    for p in paths:
        if p.exists():
            mlflow.log_artifact(str(p), artifact_path=artifact_path)
