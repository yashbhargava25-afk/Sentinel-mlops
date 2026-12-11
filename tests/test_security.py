"""ML security tests: SHA-256 tamper detection, OOD guard, RBAC auth, rate limiting, audit trail."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mlpipe.config import get_settings
from security.artifacts import ArtifactIntegrityError
from security.audit import get_audit_logger
from security.auth import create_jwt_token
from security.rate_limit import get_rate_limiter
from serving.api import app, get_registry_cache
from training.registry import load_model_by_alias


def test_ood_detector_flags_extreme_perturbation_and_penalizes_confidence(trained):
    get_rate_limiter().reset()
    get_registry_cache().reload()
    client = TestClient(app)

    extreme = {
        "num_0": 18.0,
        "num_1": -18.0,
        "num_2": 17.5,
        "num_3": -16.2,
        "num_4": 15.0,
        "num_5": 19.0,
        "segment": "D",
    }
    r = client.post("/api/v1/predict", json=extreme)
    assert r.status_code == 200
    body = r.json()
    assert body["is_ood"] is True
    assert body["confidence_penalty_applied"] is True
    assert abs(body["probability"] - 0.5) <= abs(body["raw_probability"] - 0.5) + 1e-6


def test_rbac_enforcement_for_api_key_and_jwt(trained):
    cfg = get_settings()
    get_rate_limiter().reset()
    client = TestClient(app)

    # Missing credentials -> 401
    r_unauth = client.post("/api/v1/models/reload")
    assert r_unauth.status_code == 401

    # Operator key cannot call admin-only /models/reload -> 403
    r_op = client.post(
        "/api/v1/models/reload",
        headers={cfg.security.api_key_header: cfg.security.operator_api_key},
    )
    assert r_op.status_code == 403

    # Admin key succeeds -> 200
    r_admin = client.post(
        "/api/v1/models/reload",
        headers={cfg.security.api_key_header: cfg.security.admin_api_key},
    )
    assert r_admin.status_code == 200

    # JWT viewer role can read /monitor/report, cannot trigger /drift/retrain
    viewer_jwt = create_jwt_token("alice", role="viewer")
    r_view = client.get(
        "/api/v1/monitor/report",
        headers={"Authorization": f"Bearer {viewer_jwt}"},
    )
    assert r_view.status_code == 200

    r_retrain_forbidden = client.post(
        "/api/v1/drift/retrain",
        headers={"Authorization": f"Bearer {viewer_jwt}"},
        json={"force": False},
    )
    assert r_retrain_forbidden.status_code == 403

    # Audit log recorded events
    events = get_audit_logger().read_recent(limit=10)
    assert len(events) > 0
    assert all("entry_hash" in e and "prev_hash" in e for e in events)


def test_rate_limiter_enforces_429(trained):
    cfg = get_settings()
    client = TestClient(app)
    limiter = get_rate_limiter()
    limiter.reset()
    orig_limit = cfg.security.rate_limit_requests
    try:
        cfg.security.rate_limit_requests = 2
        payload = {
            "num_0": 0.1,
            "num_1": 0.2,
            "num_2": 0.3,
            "num_3": 0.4,
            "num_4": 0.5,
            "num_5": 0.6,
            "segment": "A",
        }
        assert client.post("/api/v1/predict", json=payload).status_code == 200
        assert client.post("/api/v1/predict", json=payload).status_code == 200
        r3 = client.post("/api/v1/predict", json=payload)
        assert r3.status_code == 429
    finally:
        cfg.security.rate_limit_requests = orig_limit
        limiter.reset()


def test_sha256_tamper_detection_blocks_model_load(trained):
    bundle = load_model_by_alias("champion")
    model_file = bundle.bundle_dir / "model.joblib"
    original_bytes = model_file.read_bytes()
    try:
        # Tamper 1 byte inside serialized artifact
        model_file.write_bytes(original_bytes + b"\x00")
        with pytest.raises(ArtifactIntegrityError):
            load_model_by_alias("champion")
    finally:
        model_file.write_bytes(original_bytes)
        get_registry_cache().reload()
