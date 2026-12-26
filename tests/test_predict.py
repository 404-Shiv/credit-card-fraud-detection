"""Unit tests for risk tier classification and predictor loading errors."""

from pathlib import Path

import pytest

from src.predict import FraudPredictor, classify_risk_tier


def test_classify_risk_tier_boundaries() -> None:
    assert classify_risk_tier(0.80, threshold=0.50) == "HIGH"
    assert classify_risk_tier(0.50, threshold=0.50) == "HIGH"
    assert classify_risk_tier(0.25, threshold=0.50) == "MEDIUM"
    assert classify_risk_tier(0.24, threshold=0.50) == "LOW"
    assert classify_risk_tier(0.10, threshold=0.20) == "MEDIUM"
    assert classify_risk_tier(0.05, threshold=0.20) == "LOW"


def test_from_file_missing_artifact_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        FraudPredictor.from_file(missing)
