"""Leakage-free feature engineering and preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import PCA_FEATURES, RAW_FEATURES

ENGINEERED_CONTINUOUS_FEATURES = ["log_amount", "amount_zero_flag", "hour_sin", "hour_cos", "is_night_window"]
MODEL_FEATURE_NAMES = [*PCA_FEATURES, *ENGINEERED_CONTINUOUS_FEATURES]


class TransactionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive domain-relevant time and amount features from raw transaction rows."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TransactionFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[RAW_FEATURES].copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_FEATURES)

        amounts = np.clip(df["Amount"].to_numpy(dtype=float), a_min=0.0, a_max=None)
        times = df["Time"].to_numpy(dtype=float)

        hours = (times % 86_400.0) / 3_600.0
        radians = 2.0 * np.pi * (hours / 24.0)

        out = df[PCA_FEATURES].copy()
        out["log_amount"] = np.log1p(amounts)
        out["amount_zero_flag"] = (amounts <= 1.0).astype(float)
        out["hour_sin"] = np.sin(radians)
        out["hour_cos"] = np.cos(radians)
        out["is_night_window"] = ((hours >= 0.0) & (hours < 6.0)).astype(float)
        return out[MODEL_FEATURE_NAMES]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(MODEL_FEATURE_NAMES, dtype=object)


def build_preprocessor() -> Pipeline:
    """Create the preprocessing pipeline fitted exclusively on training folds."""
    scaler = ColumnTransformer(
        transformers=[
            ("pca_pass", "passthrough", PCA_FEATURES),
            ("scaled_eng", RobustScaler(), ["log_amount"]),
            ("eng_pass", "passthrough", ["amount_zero_flag", "hour_sin", "hour_cos", "is_night_window"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("engineer", TransactionFeatureEngineer()),
            ("scale", scaler),
        ]
    )
