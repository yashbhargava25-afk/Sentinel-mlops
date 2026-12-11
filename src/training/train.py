"""End-to-end training orchestrator: validate -> tune -> track -> register -> promote."""

from __future__ import annotations

import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data.generator import load_dataset, split_dataset
from data.validation import dataframe_sha256, validate_dataframe
from mlpipe import __version__
from mlpipe.config import get_settings
from security.ood import OODDetector

from .estimators import CandidateResult, benchmark_candidates
from .explainability import compute_global_shap, save_diagnostic_plots
from .promotion import evaluate_promotion_gates
from .registry import register_model_version
from .tracking import log_artifacts_dir, log_model_with_signature, start_run


def evaluate_holdout(
    pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> tuple[dict[str, float], np.ndarray]:
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    # Measure single-record inference latency (ms) across 25 warm calls
    row = X_test.iloc[[0]]
    _ = pipeline.predict_proba(row)
    latencies = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = pipeline.predict_proba(row)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    with tempfile.TemporaryDirectory() as td:
        tmp_model = Path(td) / "model.joblib"
        joblib.dump(pipeline, tmp_model)
        size_mb = tmp_model.stat().st_size / (1024 * 1024)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "inference_latency_ms": float(round(float(np.percentile(latencies, 95)), 4)),
        "model_size_mb": float(round(size_mb, 4)),
    }
    return metrics, proba


def _build_model_card(
    version_placeholder: str,
    winner: CandidateResult,
    metrics: dict[str, float],
    benchmark_table: list[dict[str, Any]],
    n_rows: int,
    dataset_sha256: str,
) -> str:
    cfg = get_settings()
    lines = [
        f"# Model Card -- {cfg.training.registered_model_name} {version_placeholder}",
        "",
        f"- **Created:** {datetime.now(timezone.utc).isoformat()}",
        f"- **mlpipe version:** {__version__}",
        f"- **Estimator:** `{winner.estimator_class}` ({winner.name})",
        f"- **Python:** {platform.python_version()}",
        f"- **Dataset SHA-256:** `{dataset_sha256}`",
        "",
        "## Training & Validation Data",
        f"- Total rows: {n_rows} (test_size={cfg.data.test_size}, seed={cfg.app.random_seed})",
        f"- Features: {', '.join(cfg.data.features)} -> Target: `{cfg.data.target}`",
        "",
        "## Holdout Evaluation",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for k in (
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "inference_latency_ms",
        "model_size_mb",
    ):
        lines.append(f"| {k} | {metrics[k]:.4f} |")

    lines += [
        "",
        "## Candidate Benchmark",
        "",
        "| Candidate | CV ROC-AUC | Holdout ROC-AUC | Holdout PR-AUC | Holdout F1 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in benchmark_table:
        lines.append(
            f"| {row['candidate']} | {row['cv_roc_auc']:.4f} | "
            f"{row['roc_auc']:.4f} | {row['pr_auc']:.4f} | {row['f1']:.4f} |"
        )
    lines += [
        "",
        "## Hyperparameters",
        "```json",
        json.dumps(winner.params, indent=2, sort_keys=True),
        "```",
    ]
    return "\n".join(lines) + "\n"


def run_training(
    df: pd.DataFrame | None = None,
    n_trials_override: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute full closed-loop training, benchmarking, MLflow registration & promotion."""
    cfg = get_settings()
    cfg.ensure_dirs()

    if df is None:
        df = load_dataset()

    val_report_path = cfg.paths.artifacts_dir / "last_validation_report.json"
    val_report = validate_dataframe(
        df, require_target=True, report_path=val_report_path, raise_on_error=True
    )
    ds_hash = val_report.dataset_sha256 or dataframe_sha256(df)

    X_train, X_test, y_train, y_test = split_dataset(df)

    with start_run(run_name=f"benchmark-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}") as parent_run:
        mlflow.log_params(
            {
                "n_rows": len(df),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "seed": cfg.app.random_seed,
                "dataset_sha256": ds_hash[:16],
                "tuner": cfg.training.tuner,
            }
        )
        mlflow.log_artifact(str(val_report_path), artifact_path="validation")

        candidates = benchmark_candidates(X_train, y_train, n_trials_override=n_trials_override)
        if not candidates:
            raise RuntimeError("No candidate estimators were enabled or available.")

        benchmark_table: list[dict[str, Any]] = []
        evaluated: list[tuple[CandidateResult, dict[str, float], np.ndarray]] = []

        for cand in candidates:
            cand_metrics, holdout_proba = evaluate_holdout(cand.pipeline, X_test, y_test)
            evaluated.append((cand, cand_metrics, holdout_proba))
            benchmark_table.append(
                {
                    "candidate": cand.name,
                    "estimator": cand.estimator_class,
                    "cv_roc_auc": round(cand.cv_score, 6),
                    **{k: round(v, 6) for k, v in cand_metrics.items()},
                }
            )
            with start_run(run_name=f"candidate-{cand.name}", nested=True):
                mlflow.log_params(
                    {"candidate": cand.name, "estimator": cand.estimator_class, **cand.params}
                )
                mlflow.log_metrics({"cv_roc_auc": cand.cv_score, **cand_metrics})

        # Select best candidate by holdout primary metric (fallback to CV order)
        primary = cfg.training.primary_metric
        winner, winner_metrics, winner_proba = max(
            evaluated,
            key=lambda item: item[1].get(primary, item[0].cv_score),
        )

        # Fit OOD Isolation Forest on clean training data
        ood_detector = OODDetector(
            contamination=cfg.security.ood_contamination,
            random_state=cfg.app.random_seed,
        ).fit(winner.pipeline, X_train, cfg.data.numeric_features)

        with tempfile.TemporaryDirectory() as tmp_artifacts:
            tmp_dir = Path(tmp_artifacts)
            plots = save_diagnostic_plots(winner.pipeline, X_test, y_test, tmp_dir)
            shap_plot = tmp_dir / "shap_importance.png"
            shap_importance = compute_global_shap(winner.pipeline, X_test, out_plot_path=shap_plot)
            (tmp_dir / "shap_importance.json").write_text(
                json.dumps(shap_importance, indent=2), encoding="utf-8"
            )
            (tmp_dir / "benchmark.json").write_text(
                json.dumps(benchmark_table, indent=2), encoding="utf-8"
            )
            log_artifacts_dir(
                [
                    plots["confusion_matrix"],
                    plots["roc_curve"],
                    shap_plot,
                    tmp_dir / "shap_importance.json",
                    tmp_dir / "benchmark.json",
                ],
                artifact_path="evaluation",
            )

        mlflow.log_params({"winning_candidate": winner.name, **winner.params})
        mlflow.log_metrics(winner_metrics)

        model_info = log_model_with_signature(
            pipeline=winner.pipeline,
            X_sample=X_train,
            registered_model_name=cfg.training.registered_model_name,
        )
        mlflow_version = (
            str(model_info.registered_model_version)
            if model_info.registered_model_version
            else None
        )

        card = _build_model_card(
            "{{VERSION}}",
            winner,
            winner_metrics,
            benchmark_table,
            len(df),
            ds_hash,
        )
        record_meta = {
            **winner_metrics,
            "estimator": winner.estimator_class,
            "candidate_name": winner.name,
            "n_rows": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "seed": cfg.app.random_seed,
            "dataset_sha256": ds_hash,
            "mlflow_run_id": parent_run.info.run_id,
            "shap_importance": shap_importance,
            "benchmark": benchmark_table,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

        challenger_version = register_model_version(
            pipeline=winner.pipeline,
            ood_detector=ood_detector,
            X_train=X_train,
            holdout_scores=winner_proba,
            metrics=record_meta,
            model_card=card,
            run_id=parent_run.info.run_id,
            model_uri=model_info.model_uri,
            mlflow_version=mlflow_version,
            dataset_sha256=ds_hash,
            alias=cfg.serving.challenger_alias,
        )

        decision = evaluate_promotion_gates(
            challenger_version=challenger_version,
            challenger_metrics=winner_metrics,
            X_train_ref=X_train,
            holdout_scores=winner_proba,
        )

    summary = {
        "challenger_version": challenger_version,
        "promoted_to_champion": decision.promoted,
        "champion_version": decision.new_champion_version,
        "previous_champion_version": decision.previous_champion_version,
        "promotion_reasons": decision.reasons,
        "winning_candidate": winner.name,
        "estimator": winner.estimator_class,
        "metrics": winner_metrics,
        "benchmark": benchmark_table,
        "dataset_sha256": ds_hash,
        "mlflow_run_id": parent_run.info.run_id,
    }
    if verbose:
        _print_summary(summary)
    return summary


def _print_summary(summary: dict[str, Any]) -> None:
    m = summary["metrics"]
    print("=" * 68)
    print("sentinel-mlops training & benchmarking complete")
    print("=" * 68)
    print(f"winning candidate : {summary['winning_candidate']} ({summary['estimator']})")
    print(f"mlflow run id     : {summary['mlflow_run_id']}")
    print(f"dataset sha256    : {summary['dataset_sha256'][:16]}...")
    print("-" * 68)
    print(f"roc_auc  : {m['roc_auc']:.4f} | pr_auc : {m['pr_auc']:.4f} | f1 : {m['f1']:.4f}")
    print(f"latency  : {m['inference_latency_ms']:.2f} ms | size : {m['model_size_mb']:.3f} MB")
    print("-" * 68)
    print(f"registered @challenger : v{summary['challenger_version']}")
    if summary["promoted_to_champion"]:
        print(f"promoted   @champion   : v{summary['champion_version']}")
    else:
        print(f"promotion HELD         : {'; '.join(summary['promotion_reasons'])}")
    print("=" * 68)
