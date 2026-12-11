"""FastAPI serving tests: health probes, SHAP, batch CSV/JSON, canary/shadow, and dashboard."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient

from mlpipe.config import get_settings
from security.rate_limit import get_rate_limiter
from serving.api import app, get_registry_cache
from serving.inference_store import get_inference_store


def _client(trained):
    get_rate_limiter().reset()
    get_registry_cache().reload()
    return TestClient(app)


def test_health_live_and_ready(trained):
    client = _client(trained)
    r_live = client.get("/health/live")
    assert r_live.status_code == 200
    assert r_live.json()["status"] == "alive"

    r_ready = client.get("/health/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"
    assert r_ready.json()["sha256_verified"] is True


def test_model_info_and_dashboard_and_metrics(trained):
    client = _client(trained)
    r_info = client.get("/api/v1/model/info")
    assert r_info.status_code == 200
    body = r_info.json()
    assert body["champion"]["sha256_verified"] is True
    assert "roc_auc" in body["champion"]["metrics"]

    r_dash = client.get("/dashboard")
    assert r_dash.status_code == 200
    assert "Sentinel MLOps Control Center" in r_dash.text

    r_met = client.get("/metrics")
    assert r_met.status_code == 200
    assert "mlpipe_requests_total" in r_met.text


def test_predict_returns_shap_top3_and_persists_inference_store(trained):
    client = _client(trained)
    payload = {
        "num_0": 0.5,
        "num_1": -1.2,
        "num_2": 0.3,
        "num_3": 2.1,
        "num_4": -0.7,
        "num_5": 1.0,
        "segment": "A",
    }
    r = client.post("/api/v1/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert len(body["top_drivers"]) == 3
    assert all(d["direction"] in ("positive", "negative") for d in body["top_drivers"])

    recent = get_inference_store().get_recent(limit=5)
    assert any(row["request_id"] == body["request_id"] for row in recent)


def test_predict_batch_json_and_csv(trained):
    client = _client(trained)
    rec = {
        "num_0": 0.4,
        "num_1": -0.5,
        "num_2": 0.2,
        "num_3": 1.1,
        "num_4": -0.3,
        "num_5": 0.7,
        "segment": "B",
    }
    r_json = client.post("/api/v1/predict/batch", json={"records": [rec, rec]})
    assert r_json.status_code == 200
    assert r_json.json()["count"] == 2

    csv_buf = io.BytesIO(
        b"num_0,num_1,num_2,num_3,num_4,num_5,segment\n0.4,-0.5,0.2,1.1,-0.3,0.7,C\n"
    )
    r_csv = client.post(
        "/api/v1/predict/batch",
        files={"file": ("batch.csv", csv_buf, "text/csv")},
    )
    assert r_csv.status_code == 200
    assert r_csv.json()["count"] == 1


def test_canary_and_shadow_routing(trained):
    cfg = get_settings()
    client = _client(trained)
    cache = get_registry_cache()
    # Simulate distinct challenger in cache for routing check
    cache.challenger = cache.champion
    orig_shadow = cfg.serving.shadow_mode
    try:
        cfg.serving.shadow_mode = True
        r = client.post(
            "/api/v1/predict",
            json={
                "num_0": 0.2,
                "num_1": 0.1,
                "num_2": -0.4,
                "num_3": 0.8,
                "num_4": 0.3,
                "num_5": -0.2,
                "segment": "A",
            },
        )
        assert r.status_code == 200
        assert r.json()["shadow_prediction"] is not None
    finally:
        cfg.serving.shadow_mode = orig_shadow
        cache.reload()
