"""Unit tests for data validation and leakage-free feature engineering."""

import numpy as np
import pandas as pd
import pytest

from data.generate_data import generate_synthetic_transactions, validate_dataframe
from src.features import MODEL_FEATURE_NAMES, TransactionFeatureEngineer, build_preprocessor


def test_synthetic_generator_schema_and_balance():
    df = generate_synthetic_transactions(n_samples=1000, fraud_ratio=0.02, seed=7)
    validate_dataframe(df, require_target=True)
    assert len(df) == 1000
    assert int(df["Class"].sum()) == 20
    assert df["Amount"].min() > 0


def test_validate_dataframe_rejects_missing_columns():
    df = pd.DataFrame({"Time": [1.0], "Amount": [10.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataframe(df, require_target=False)


def test_feature_engineer_outputs_expected_columns_and_no_nans():
    df = generate_synthetic_transactions(n_samples=200, fraud_ratio=0.05, seed=1)
    engineer = TransactionFeatureEngineer()
    transformed = engineer.fit_transform(df)
    assert list(transformed.columns) == MODEL_FEATURE_NAMES
    assert not transformed.isna().any().any()
    # Cyclical hour features bounded in [-1, 1]
    assert transformed["hour_sin"].between(-1.0, 1.0).all()
    assert transformed["hour_cos"].between(-1.0, 1.0).all()


def test_preprocessor_scales_only_on_train_split():
    df = generate_synthetic_transactions(n_samples=300, fraud_ratio=0.05, seed=11)
    train_df = df.iloc[:200].copy()
    test_df = df.iloc[200:].copy()

    pre = build_preprocessor()
    pre.fit(train_df)
    X_test_scaled = pre.transform(test_df)
    assert X_test_scaled.shape == (100, len(MODEL_FEATURE_NAMES))
    assert np.isfinite(X_test_scaled).all()
