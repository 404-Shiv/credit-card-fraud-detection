"""Reusable inference service and per-transaction risk factor explanation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data.generate_data import validate_dataframe
from src.config import MEDIUM_RISK_MIN, MODEL_ARTIFACT_PATH, RAW_FEATURES, TARGET_COLUMN


def classify_risk_tier(probability: float, threshold: float) -> str:
    """Map fraud probability to a human-readable operational risk tier."""
    if probability >= threshold:
        return "HIGH"
    if probability >= min(MEDIUM_RISK_MIN, threshold * 0.5):
        return "MEDIUM"
    return "LOW"


class FraudPredictor:
    """Loads a trained fraud pipeline bundle and serves single or batch predictions."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.pipeline = bundle["pipeline"]
        self.model_name: str = bundle["model_name"]
        self.default_threshold: float = float(bundle["threshold"])
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.importance_map: dict[str, float] = {
            item["feature"]: float(item["importance"])
            for item in bundle.get("feature_importances", [])
        }
        self.train_means: dict[str, float] = bundle.get("train_feature_means", {})
        self.train_stds: dict[str, float] = bundle.get("train_feature_stds", {})

    @classmethod
    def from_file(cls, model_path: Path = MODEL_ARTIFACT_PATH) -> "FraudPredictor":
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run 'python -m src.train' first."
            )
        bundle = joblib.load(model_path)
        return cls(bundle)

    def _explain_row(self, raw_df: pd.DataFrame, top_k: int = 5) -> list[dict[str, Any]]:
        engineer = self.pipeline.named_steps["preprocessor"].named_steps["engineer"]
        engineered = engineer.transform(raw_df).iloc[0]

        drivers: list[dict[str, Any]] = []
        for feat in self.feature_names:
            val = float(engineered[feat])
            mean = self.train_means.get(feat, 0.0)
            std = self.train_stds.get(feat, 1.0) or 1.0
            z_score = (val - mean) / std
            weight = self.importance_map.get(feat, 0.01)
            impact = abs(z_score) * weight
            drivers.append(
                {
                    "feature": feat,
                    "value": round(val, 4),
                    "z_score": round(z_score, 3),
                    "importance": round(weight, 4),
                    "impact_score": round(impact, 4),
                }
            )

        drivers.sort(key=lambda item: item["impact_score"], reverse=True)
        return drivers[:top_k]

    def predict_one(self, transaction: dict[str, float], threshold: float | None = None) -> dict[str, Any]:
        """Score a single transaction dictionary."""
        missing = [col for col in RAW_FEATURES if col not in transaction]
        if missing:
            raise ValueError(f"Missing required transaction features: {', '.join(missing)}")

        active_threshold = self.default_threshold if threshold is None else float(threshold)
        row_df = pd.DataFrame([{col: float(transaction[col]) for col in RAW_FEATURES}])
        validate_dataframe(row_df, require_target=False)

        prob = float(self.pipeline.predict_proba(row_df)[:, 1][0])
        is_fraud = prob >= active_threshold
        return {
            "fraud_probability": round(prob, 6),
            "threshold_used": round(active_threshold, 4),
            "is_fraud": bool(is_fraud),
            "risk_tier": classify_risk_tier(prob, active_threshold),
            "model_name": self.model_name,
            "top_risk_factors": self._explain_row(row_df),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: float | None = None,
        max_rows_returned: int = 250,
    ) -> dict[str, Any]:
        """Score a DataFrame of transactions and return summary plus top risky rows."""
        validate_dataframe(df, require_target=False)
        if len(df) == 0:
            raise ValueError("Input CSV contains no transaction rows.")

        active_threshold = self.default_threshold if threshold is None else float(threshold)

        probs = self.pipeline.predict_proba(df[RAW_FEATURES])[:, 1]
        is_fraud_arr = probs >= active_threshold
        tiers = [classify_risk_tier(float(p), active_threshold) for p in probs]

        records: list[dict[str, Any]] = []
        has_actual = TARGET_COLUMN in df.columns
        for idx, (prob, flagged, tier) in enumerate(zip(probs, is_fraud_arr, tiers)):
            entry: dict[str, Any] = {
                "row_index": int(idx),
                "Time": round(float(df.iloc[idx]["Time"]), 2),
                "Amount": round(float(df.iloc[idx]["Amount"]), 2),
                "fraud_probability": round(float(prob), 6),
                "is_fraud": bool(flagged),
                "risk_tier": tier,
            }
            if has_actual:
                entry["actual_class"] = int(df.iloc[idx][TARGET_COLUMN])
            records.append(entry)

        records.sort(key=lambda r: r["fraud_probability"], reverse=True)
        flagged_amounts = float(df.loc[is_fraud_arr, "Amount"].sum())

        return {
            "model_name": self.model_name,
            "threshold_used": round(active_threshold, 4),
            "summary": {
                "total_transactions": int(len(df)),
                "flagged_count": int(np.sum(is_fraud_arr)),
                "flagged_rate": round(float(np.mean(is_fraud_arr)), 6),
                "high_risk_count": sum(1 for t in tiers if t == "HIGH"),
                "medium_risk_count": sum(1 for t in tiers if t == "MEDIUM"),
                "low_risk_count": sum(1 for t in tiers if t == "LOW"),
                "total_flagged_amount": round(flagged_amounts, 2),
            },
            "predictions": records[:max_rows_returned],
        }
