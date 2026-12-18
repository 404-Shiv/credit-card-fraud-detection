"""Synthetic credit card transaction generator and CSV dataset loader.

Matches the standard Kaggle/ULB creditcard.csv schema:
Time, V1..V28, Amount, Class (0 = legitimate, 1 = fraud).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATASET_PATH, PCA_FEATURES, RANDOM_SEED, RAW_FEATURES, TARGET_COLUMN


def generate_synthetic_transactions(
    n_samples: int = 25_000,
    fraud_ratio: float = 0.004,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a realistic imbalanced credit card transaction dataset.

    Fraud cases blend multiple realistic patterns (card-testing micro-charges,
    high-value off-hour bursts, and subtle PCA-feature drifts) with overlap
    so model evaluation reflects genuine classification trade-offs.
    """
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100.")
    if not (0.0 < fraud_ratio < 0.5):
        raise ValueError("fraud_ratio must be strictly between 0 and 0.5.")

    rng = np.random.default_rng(seed)
    n_fraud = max(10, int(round(n_samples * fraud_ratio)))
    n_legit = n_samples - n_fraud

    # 48-hour transaction window (0 to 172,800 seconds)
    legit_time = rng.uniform(0, 172_800, size=n_legit)
    # Fraud slightly skewed toward late-night / early-morning hours
    hour_weights = np.array(
        [
            0.08, 0.09, 0.09, 0.08, 0.06, 0.04,
            0.03, 0.02, 0.02, 0.02, 0.02, 0.03,
            0.03, 0.03, 0.03, 0.03, 0.03, 0.04,
            0.04, 0.04, 0.04, 0.04, 0.05, 0.05,
        ],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()
    fraud_hours = rng.choice(np.arange(24), size=n_fraud, p=hour_weights)
    fraud_day = rng.integers(0, 2, size=n_fraud) * 86_400
    fraud_time = np.clip(fraud_day + fraud_hours * 3_600 + rng.uniform(0, 3_600, size=n_fraud), 0, 172_800)

    # Legitimate PCA components (~N(0, 1) with varying spread)
    legit_v = rng.normal(0.0, 1.0, size=(n_legit, 28))
    # Add occasional legitimate outliers to create realistic false-positive pressure
    noisy_idx = rng.choice(n_legit, size=max(1, int(0.02 * n_legit)), replace=False)
    legit_v[noisy_idx, 13] -= rng.uniform(1.0, 3.0, size=len(noisy_idx))
    legit_v[noisy_idx, 3] += rng.uniform(0.8, 2.5, size=len(noisy_idx))

    # Fraudulent PCA components: 3 archetypes (obvious, moderate, subtle)
    fraud_v = rng.normal(0.0, 1.05, size=(n_fraud, 28))
    archetypes = rng.choice([0, 1, 2], size=n_fraud, p=[0.50, 0.35, 0.15])

    # Key fraud-correlated components + non-linear interaction patterns
    for idx, kind in enumerate(archetypes):
        if kind == 0:  # Strong signature
            fraud_v[idx, 13] -= rng.uniform(3.8, 6.5)   # V14
            fraud_v[idx, 16] -= rng.uniform(3.0, 5.8)   # V17
            fraud_v[idx, 11] -= rng.uniform(2.5, 4.8)   # V12
            fraud_v[idx, 9] -= rng.uniform(1.8, 4.0)    # V10
            fraud_v[idx, 3] += rng.uniform(2.0, 4.5)    # V4
            fraud_v[idx, 10] += rng.uniform(1.8, 3.8)   # V11
        elif kind == 1:  # Moderate signature with non-linear pair shift
            fraud_v[idx, 13] -= rng.uniform(2.4, 4.0)
            fraud_v[idx, 16] -= rng.uniform(1.8, 3.5)
            fraud_v[idx, 3] += rng.uniform(1.4, 3.0)
            fraud_v[idx, 1] += rng.uniform(1.2, 2.8)    # V2
            fraud_v[idx, 6] = -abs(fraud_v[idx, 6]) - rng.uniform(1.0, 2.2)
        else:  # Subtle / borderline
            fraud_v[idx, 13] -= rng.uniform(1.2, 2.5)
            fraud_v[idx, 9] -= rng.uniform(1.0, 2.2)
            fraud_v[idx, 3] += rng.uniform(0.8, 2.0)

    # Transaction amounts
    legit_amount = np.round(np.clip(rng.lognormal(mean=3.3, sigma=1.15, size=n_legit), 0.50, 5_500.0), 2)

    fraud_amount = np.empty(n_fraud, dtype=float)
    for idx, kind in enumerate(archetypes):
        if kind == 0:
            # Mix of card-testing micro-amounts and large unauthorized purchases
            if rng.random() < 0.45:
                fraud_amount[idx] = round(float(rng.uniform(0.50, 8.00)), 2)
            else:
                fraud_amount[idx] = round(float(rng.uniform(250.0, 2_800.0)), 2)
        else:
            fraud_amount[idx] = round(float(np.clip(rng.lognormal(mean=4.2, sigma=1.35), 1.0, 4_000.0)), 2)

    legit_df = pd.DataFrame(legit_v, columns=PCA_FEATURES)
    legit_df.insert(0, "Time", np.round(legit_time, 1))
    legit_df["Amount"] = legit_amount
    legit_df[TARGET_COLUMN] = 0

    fraud_df = pd.DataFrame(fraud_v, columns=PCA_FEATURES)
    fraud_df.insert(0, "Time", np.round(fraud_time, 1))
    fraud_df["Amount"] = fraud_amount
    fraud_df[TARGET_COLUMN] = 1

    combined = pd.concat([legit_df, fraud_df], ignore_index=True)
    combined = combined.sort_values("Time", kind="mergesort").reset_index(drop=True)
    return combined[[*RAW_FEATURES, TARGET_COLUMN]]


def load_dataset(path: str | Path | None = None, generate_if_missing: bool = True) -> pd.DataFrame:
    """Load and validate a credit card transaction CSV dataset.

    If the default path does not exist and generate_if_missing is True,
    creates and saves the synthetic dataset automatically.
    """
    dataset_path = Path(path) if path is not None else DEFAULT_DATASET_PATH

    if not dataset_path.exists():
        if generate_if_missing and path is None:
            dataset_path.parent.mkdir(parents=True, exist_ok=True)
            df = generate_synthetic_transactions()
            df.to_csv(dataset_path, index=False)
            return df
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    validate_dataframe(df, require_target=True)
    return df


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> None:
    """Validate that a DataFrame matches the expected transaction schema."""
    required = [*RAW_FEATURES, TARGET_COLUMN] if require_target else list(RAW_FEATURES)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if df[RAW_FEATURES].isna().any().any():
        raise ValueError("Input features contain missing (NaN) values.")

    if require_target:
        unique_classes = set(df[TARGET_COLUMN].dropna().unique().tolist())
        if not unique_classes.issubset({0, 1}):
            raise ValueError(f"Target column '{TARGET_COLUMN}' must contain only 0 and 1, got {unique_classes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic credit card transactions CSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH, help="Output CSV path.")
    parser.add_argument("--samples", type=int, default=25_000, help="Total number of transactions.")
    parser.add_argument("--fraud-ratio", type=float, default=0.004, help="Fraction of fraudulent rows.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_transactions(
        n_samples=args.samples,
        fraud_ratio=args.fraud_ratio,
        seed=args.seed,
    )
    df.to_csv(args.output, index=False)
    fraud_count = int(df[TARGET_COLUMN].sum())
    print(f"Saved {len(df):,} transactions ({fraud_count} fraud, {fraud_count / len(df):.3%}) to {args.output}")


if __name__ == "__main__":
    main()
