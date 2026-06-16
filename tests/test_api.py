"""API tests using FastAPI's TestClient."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import _EXAMPLE_TRANSACTION
from src.inference.predictor import RAW_INPUT_COLUMNS


def _client(trained_metadata) -> TestClient:
    # ``trained_metadata`` guarantees a model bundle exists before startup.
    return TestClient(app)


def test_root(trained_metadata):
    with _client(trained_metadata) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "message" in resp.json()


def test_health_reports_loaded_model(trained_metadata):
    with _client(trained_metadata) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_predict_happy_path(trained_metadata):
    with _client(trained_metadata) as client:
        resp = client.post("/predict", json=_EXAMPLE_TRANSACTION)
        assert resp.status_code == 200
        body = resp.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert isinstance(body["is_fraud"], bool)
        assert "model_version" in body


def test_predict_validation_error(trained_metadata):
    with _client(trained_metadata) as client:
        # Missing all the V-features -> 422 from request validation.
        resp = client.post("/predict", json={"Time": 1.0, "Amount": 10.0})
        assert resp.status_code == 422


def test_predict_accepts_all_raw_columns(trained_metadata):
    payload = {col: 0.0 for col in RAW_INPUT_COLUMNS}
    payload["Amount"] = 25.0
    with _client(trained_metadata) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
