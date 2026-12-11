"""High-availability FastAPI microservice with canary/shadow routing, SHAP, OOD, RBAC, and UI."""

from __future__ import annotations

import io
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from data.generator import generate_shifted_dataset
from data.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelAliasSummary,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    ShadowResult,
)
from data.validation import validate_dataframe
from mlpipe import __version__
from mlpipe.config import get_settings
from monitoring.baseline import load_baseline
from monitoring.drift import detect_drift
from monitoring.metrics import (
    INFERENCE_LATENCY,
    LATENCY_TRACKER,
    MAX_PSI_GAUGE,
    OOD_REQUESTS,
    PREDICTION_DRIFT_PSI_GAUGE,
    PREDICTION_ERRORS,
    REQUEST_COUNT,
    render_metrics,
)
from monitoring.retrainer import evaluate_and_trigger_retrain, get_recent_alerts
from security.artifacts import ArtifactIntegrityError
from security.audit import get_audit_logger
from security.auth import AuthContext, require_role
from security.rate_limit import enforce_rate_limit
from training.explainability import compute_top_shap_drivers
from training.promotion import rollback_champion
from training.registry import ModelBundle, list_registered_versions

from .inference_store import get_inference_store
from .model_loader import ModelRegistryCache

logger = logging.getLogger("mlpipe.serving")

_CACHE = ModelRegistryCache()
_DASHBOARD_PATH = Path(__file__).with_name("dashboard.html")


def get_registry_cache() -> ModelRegistryCache:
    return _CACHE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _CACHE.reload()
    except Exception as exc:
        logger.warning("Startup model preload skipped/failed: %s", exc)
    yield


app = FastAPI(
    title="sentinel-mlops inference API",
    version=__version__,
    description=(
        "Closed-loop production ML microservice with MLflow @champion/@challenger, "
        "SHAP, OOD guardrails, and drift monitoring."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    REQUEST_COUNT.labels(
        endpoint=request.url.path,
        method=request.method,
        status=str(response.status_code),
    ).inc()
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/health/ready")
def health_ready() -> JSONResponse:
    try:
        champ = _CACHE.ensure_loaded()
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "ready",
                "champion_version": champ.version,
                "sha256_verified": champ.sha256_verified,
            },
        )
    except ArtifactIntegrityError as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "integrity_error", "detail": str(exc)},
        )
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "champion_version": None},
        )


@app.get("/health")
def health() -> JSONResponse:
    return health_ready()


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(content=render_metrics(), media_type="text/plain; version=0.0.4")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_ui() -> HTMLResponse:
    if not _DASHBOARD_PATH.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return HTMLResponse(content=_DASHBOARD_PATH.read_text(encoding="utf-8"))


def _summarize_bundle(bundle: ModelBundle | None) -> ModelAliasSummary | None:
    if bundle is None:
        return None
    return ModelAliasSummary(
        alias=bundle.alias,
        version=f"v{bundle.version}",
        estimator=str(bundle.metrics.get("estimator", "unknown")),
        metrics={
            k: bundle.metrics.get(k)
            for k in (
                "roc_auc",
                "pr_auc",
                "f1",
                "accuracy",
                "precision",
                "recall",
                "inference_latency_ms",
                "model_size_mb",
                "shap_importance",
                "benchmark",
            )
            if k in bundle.metrics
        },
        sha256_verified=bundle.sha256_verified,
        manifest_sha256=bundle.manifest_sha256[:16] if bundle.manifest_sha256 else None,
    )


@app.get("/api/v1/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    cfg = get_settings()
    try:
        champ = _CACHE.ensure_loaded()
    except ArtifactIntegrityError as exc:
        raise HTTPException(
            status_code=503, detail=f"Model integrity verification failed: {exc}"
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="No @champion model is currently loaded"
        ) from exc

    return ModelInfoResponse(
        registered_model_name=cfg.training.registered_model_name,
        champion=_summarize_bundle(champ),
        challenger=_summarize_bundle(_CACHE.challenger),
        canary_weight=cfg.serving.canary_weight,
        shadow_mode=cfg.serving.shadow_mode,
        feature_schema=champ.feature_schema,
    )


@app.get("/api/v1/models/versions")
def model_versions() -> dict[str, Any]:
    return {"versions": list_registered_versions()}


def _score_single_row(
    request_id: str,
    row_dict: dict[str, Any],
    frame: pd.DataFrame,
    primary: ModelBundle,
    shadow: ModelBundle | None,
    explain: bool = True,
) -> PredictionResponse:
    cfg = get_settings()
    t0 = time.perf_counter()

    ood_res = primary.ood_detector.score_batch(primary.pipeline, frame)[0]
    raw_proba = float(primary.pipeline.predict_proba(frame)[0, 1])
    adj_proba = primary.ood_detector.apply_confidence_penalty(
        raw_proba, ood_res.is_ood, cfg.serving.ood_confidence_penalty
    )
    pred = int(adj_proba >= cfg.serving.decision_threshold)

    drivers = compute_top_shap_drivers(primary.pipeline, frame, top_k=3) if explain else []

    shadow_res: ShadowResult | None = None
    if shadow is not None:
        try:
            s_proba = float(shadow.pipeline.predict_proba(frame)[0, 1])
            s_pred = int(s_proba >= cfg.serving.decision_threshold)
            shadow_res = ShadowResult(
                model_version=f"v{shadow.version}",
                model_alias=shadow.alias,
                prediction=s_pred,
                probability=round(s_proba, 6),
            )
        except Exception as exc:
            logger.warning("Shadow prediction failed: %s", exc)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    INFERENCE_LATENCY.labels(model_alias=primary.alias, endpoint="/api/v1/predict").observe(
        latency_ms / 1000.0
    )
    LATENCY_TRACKER.record(latency_ms, error=False)
    if ood_res.is_ood:
        OOD_REQUESTS.inc()

    get_inference_store().log_prediction(
        request_id=request_id,
        model_version=f"v{primary.version}",
        model_alias=primary.alias,
        features=row_dict,
        probability=round(adj_proba, 6),
        raw_probability=round(raw_proba, 6),
        prediction=pred,
        is_ood=ood_res.is_ood,
        ood_score=ood_res.ood_score,
        latency_ms=round(latency_ms, 3),
        shadow_version=shadow_res.model_version if shadow_res else None,
        shadow_probability=shadow_res.probability if shadow_res else None,
        shadow_prediction=shadow_res.prediction if shadow_res else None,
    )

    return PredictionResponse(
        request_id=request_id,
        prediction=pred,
        probability=round(adj_proba, 6),
        raw_probability=round(raw_proba, 6),
        model_version=f"v{primary.version}",
        model_alias=primary.alias,
        is_ood=ood_res.is_ood,
        ood_score=ood_res.ood_score,
        confidence_penalty_applied=ood_res.is_ood,
        top_drivers=drivers,
        shadow_prediction=shadow_res,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict(
    payload: PredictionRequest,
    _rl: None = Depends(enforce_rate_limit),
) -> PredictionResponse:
    try:
        primary, shadow = _CACHE.select_primary_and_shadow()
    except ArtifactIntegrityError as exc:
        PREDICTION_ERRORS.labels(reason="integrity_error").inc()
        raise HTTPException(
            status_code=503, detail="Model artifact integrity verification failed"
        ) from exc
    except FileNotFoundError as exc:
        PREDICTION_ERRORS.labels(reason="model_unavailable").inc()
        raise HTTPException(status_code=503, detail="No @champion model available") from exc

    req_id = uuid.uuid4().hex[:12]
    frame = payload.to_frame()
    try:
        return _score_single_row(
            request_id=req_id,
            row_dict=payload.model_dump(),
            frame=frame,
            primary=primary,
            shadow=shadow,
            explain=True,
        )
    except Exception as exc:
        LATENCY_TRACKER.record(0.0, error=True)
        PREDICTION_ERRORS.labels(reason="inference_error").inc()
        logger.exception("Prediction failed for request %s", req_id)
        raise HTTPException(
            status_code=400, detail="Prediction failed due to invalid input"
        ) from exc


@app.post("/api/v1/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: Request,
    file: UploadFile | None = File(default=None),
    _rl: None = Depends(enforce_rate_limit),
) -> BatchPredictionResponse:
    cfg = get_settings()
    try:
        primary, shadow = _CACHE.select_primary_and_shadow()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="No @champion model available") from exc

    t0 = time.perf_counter()
    req_id = uuid.uuid4().hex[:12]

    records: list[PredictionRequest] = []
    if file is not None:
        raw_bytes = await file.read()
        try:
            df_in = pd.read_csv(io.BytesIO(raw_bytes))
            validate_dataframe(df_in, require_target=False, raise_on_error=True)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid CSV batch: {exc}") from exc
        if len(df_in) > cfg.serving.max_batch_size:
            raise HTTPException(
                status_code=413,
                detail=f"Batch size {len(df_in)} exceeds max {cfg.serving.max_batch_size}",
            )
        for row in df_in[cfg.data.features].to_dict(orient="records"):
            records.append(PredictionRequest(**row))
    else:
        try:
            body = await request.json()
            parsed = BatchPredictionRequest(**body)
            records = parsed.records
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid JSON batch payload: {exc}"
            ) from exc

    results: list[PredictionResponse] = []
    for idx, rec in enumerate(records):
        sub_id = f"{req_id}-{idx}"
        results.append(
            _score_single_row(
                request_id=sub_id,
                row_dict=rec.model_dump(),
                frame=rec.to_frame(),
                primary=primary,
                shadow=shadow,
                explain=False,
            )
        )

    total_ms = (time.perf_counter() - t0) * 1000.0
    return BatchPredictionResponse(
        request_id=req_id,
        count=len(results),
        model_version=f"v{primary.version}",
        model_alias=primary.alias,
        ood_count=sum(1 for r in results if r.is_ood),
        latency_ms=round(total_ms, 3),
        predictions=results,
    )


@app.post("/api/v1/models/reload")
def reload_models(
    request: Request,
    auth: AuthContext = Depends(require_role("admin")),
) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    try:
        champ, chal = _CACHE.reload()
    except ArtifactIntegrityError as exc:
        get_audit_logger().log_event(
            "MODEL_RELOAD",
            actor=auth.actor,
            role=auth.role,
            client_ip=client_ip,
            outcome="blocked_tamper",
            details={"error": str(exc)},
        )
        raise HTTPException(
            status_code=503, detail=f"Artifact integrity check failed: {exc}"
        ) from exc

    get_audit_logger().log_event(
        "MODEL_RELOAD",
        actor=auth.actor,
        role=auth.role,
        client_ip=client_ip,
        outcome="success",
        details={
            "champion": f"v{champ.version}" if champ else None,
            "challenger": f"v{chal.version}" if chal else None,
        },
    )
    return {
        "status": "reloaded",
        "champion_version": f"v{champ.version}" if champ else None,
        "challenger_version": f"v{chal.version}" if chal else None,
        "sha256_verified": champ.sha256_verified if champ else False,
    }


class RollbackRequest(BaseModel):
    target_version: str | None = None


@app.post("/api/v1/models/rollback")
def rollback_model_endpoint(
    request: Request,
    body: RollbackRequest | None = None,
    auth: AuthContext = Depends(require_role("admin")),
) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    target = body.target_version.lstrip("v") if body and body.target_version else None
    try:
        res = rollback_champion(target_version=target, actor=auth.actor)
        champ, chal = _CACHE.reload()
        return {
            "status": "rolled_back",
            **res,
            "active_champion": f"v{champ.version}" if champ else None,
            "active_challenger": f"v{chal.version}" if chal else None,
        }
    except Exception as exc:
        get_audit_logger().log_event(
            "CHAMPION_ROLLBACK",
            actor=auth.actor,
            role=auth.role,
            client_ip=client_ip,
            outcome="failed",
            details={"error": str(exc)},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/monitor/report")
def monitor_report(
    limit: int = 500,
    _auth: AuthContext = Depends(require_role("viewer")),
) -> dict[str, Any]:
    champ = _CACHE.ensure_loaded()
    baseline = load_baseline(champ.baseline_path)
    df_live, live_scores = get_inference_store().get_feature_dataframe(limit=limit)

    if df_live.empty:
        # Return baseline-aligned empty-traffic report cleanly
        report_dict = {
            "drift_detected": False,
            "severe_drift": False,
            "recommended_action": "none",
            "n_samples": 0,
            "n_features_drifted": 0,
            "max_psi": 0.0,
            "min_ks_pvalue": 1.0,
            "max_js_divergence": 0.0,
            "features": [],
            "categorical_features": [],
            "prediction_drift": None,
        }
    else:
        report = detect_drift(baseline, df_live, predicted_scores=live_scores)
        MAX_PSI_GAUGE.set(report.max_psi)
        if report.prediction_drift is not None:
            PREDICTION_DRIFT_PSI_GAUGE.set(report.prediction_drift.psi)
        report_dict = report.to_dict()

    return {
        "model_version": f"v{champ.version}",
        "drift_report": report_dict,
        "telemetry": LATENCY_TRACKER.snapshot(),
        "recent_alerts": get_recent_alerts(limit=10),
    }


class RetrainRequest(BaseModel):
    force: bool = False
    simulate_drift: bool = False


@app.post("/api/v1/drift/retrain")
def trigger_drift_retrain(
    request: Request,
    body: RetrainRequest | None = None,
    auth: AuthContext = Depends(require_role("operator")),
) -> dict[str, Any]:
    body = body or RetrainRequest()
    champ = _CACHE.ensure_loaded()

    if body.simulate_drift:
        batch_df = generate_shifted_dataset(n_samples=300, shift=3.5, scale=1.3, seed=777)
        scores = champ.pipeline.predict_proba(batch_df[get_settings().data.features])[:, 1].tolist()
    else:
        batch_df, scores = get_inference_store().get_feature_dataframe(
            limit=get_settings().monitoring.inference_window_size
        )
        if batch_df.empty:
            batch_df = generate_shifted_dataset(n_samples=300, shift=0.0, scale=1.0, seed=42)
            scores = champ.pipeline.predict_proba(batch_df[get_settings().data.features])[
                :, 1
            ].tolist()

    result = evaluate_and_trigger_retrain(
        new_batch=batch_df,
        predicted_scores=scores,
        baseline_path=champ.baseline_path,
        force_retrain=body.force,
        actor=auth.actor,
    )
    if result.get("retrain_triggered"):
        _CACHE.reload()

    client_ip = request.client.host if request.client else "unknown"
    get_audit_logger().log_event(
        "DRIFT_CHECK_ENDPOINT",
        actor=auth.actor,
        role=auth.role,
        client_ip=client_ip,
        outcome="retrained" if result.get("retrain_triggered") else "checked",
        details={"simulate_drift": body.simulate_drift, "force": body.force},
    )
    return result


@app.get("/api/v1/security/audit")
def security_audit_logs(
    limit: int = 25,
    _auth: AuthContext = Depends(require_role("admin")),
) -> dict[str, Any]:
    return {"events": get_audit_logger().read_recent(limit=limit)}
