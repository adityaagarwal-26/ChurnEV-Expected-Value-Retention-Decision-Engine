"""Tests for the FastAPI serving endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app
from src.config import ARTIFACTS_DIR


client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


def test_predict_endpoint_when_model_exists():
    if not (ARTIFACTS_DIR / "model.joblib").exists():
        # Skip prediction payload assertion if model hasn't been trained yet
        resp = client.post("/predict", json={})
        assert resp.status_code == 503
        return

    high_risk_payload = {
        "tenure_days": 45.0,
        "last_auto_renew": 0,
        "auto_renew_rate": 0.2,
        "days_to_expire": 3.0,
        "cancel_count_90d": 1.0,
        "last_is_cancel": 1,
        "secs_7d": 120.0,
        "secs_30d": 4000.0,
        "usage_ratio_7d_30d": 0.1,
        "offer_cost": 15.0,
        "offer_success_rate": 0.25,
        "clv": 180.0,
    }
    resp = client.post("/predict", json=high_risk_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["recommended_action"] in {"SEND_RETENTION_OFFER", "NO_OFFER"}
    assert len(data["top_reasons"]) == 3
