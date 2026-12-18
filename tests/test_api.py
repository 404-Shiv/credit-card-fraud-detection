"""FastAPI endpoint contract tests."""

import io
from pathlib import Path

from fastapi.testclient import TestClient

from data.generate_data import generate_synthetic_transactions
from src.api import create_app, get_predictor
from src.config import RAW_FEATURES
from src.predict import FraudPredictor
from src.train import train_and_evaluate


def test_api_health_predict_and_batch(tmp_path: Path, monkeypatch):
    csv_path = tmp_path / "api_data.csv"
    model_path = tmp_path / "fraud_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    df = generate_synthetic_transactions(n_samples=1200, fraud_ratio=0.03, seed=5)
    df.to_csv(csv_path, index=False)
    train_and_evaluate(dataset_path=csv_path, model_path=model_path, metrics_path=metrics_path)

    predictor = FraudPredictor.from_file(model_path)
    get_predictor.cache_clear()
    monkeypatch.setattr("src.api.get_predictor", lambda: predictor)
    monkeypatch.setattr("src.api.METRICS_ARTIFACT_PATH", metrics_path)

    client = TestClient(create_app())

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    assert "selected_model" in metrics_resp.json()

    sample_payload = df[RAW_FEATURES].iloc[0].to_dict()
    pred_resp = client.post("/api/predict", json=sample_payload)
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert "fraud_probability" in body
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}

    batch_csv = df[RAW_FEATURES].head(15).to_csv(index=False).encode("utf-8")
    batch_resp = client.post(
        "/api/predict/batch",
        files={"file": ("batch.csv", io.BytesIO(batch_csv), "text/csv")},
    )
    assert batch_resp.status_code == 200
    assert batch_resp.json()["summary"]["total_transactions"] == 15
