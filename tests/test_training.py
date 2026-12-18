"""Integration tests for model training, threshold tuning, and inference."""

from pathlib import Path

from data.generate_data import generate_synthetic_transactions
from src.predict import FraudPredictor
from src.train import train_and_evaluate


def test_training_pipeline_and_predictor(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "fraud_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    df = generate_synthetic_transactions(n_samples=1500, fraud_ratio=0.03, seed=99)
    df.to_csv(csv_path, index=False)

    metrics = train_and_evaluate(
        dataset_path=csv_path,
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["test_metrics"]["pr_auc"] > 0.70
    assert 0.05 <= metrics["tuned_threshold"] <= 0.95

    predictor = FraudPredictor.from_file(model_path)
    fraud_row = df[df["Class"] == 1].iloc[0].to_dict()
    legit_row = df[df["Class"] == 0].iloc[0].to_dict()

    fraud_res = predictor.predict_one(fraud_row)
    legit_res = predictor.predict_one(legit_row)

    assert 0.0 <= fraud_res["fraud_probability"] <= 1.0
    assert len(fraud_res["top_risk_factors"]) == 5
    assert fraud_res["fraud_probability"] > legit_res["fraud_probability"]

    batch_res = predictor.predict_batch(df.head(50))
    assert batch_res["summary"]["total_transactions"] == 50
    assert len(batch_res["predictions"]) == 50
