"""Model training, cross-validation benchmarking, threshold tuning, and artifact persistence."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from data.generate_data import load_dataset
from src.config import (
    DEFAULT_DATASET_PATH,
    METRICS_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    RANDOM_SEED,
    RAW_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.evaluate import compute_classification_metrics, sample_curves, tune_decision_threshold
from src.features import MODEL_FEATURE_NAMES, build_preprocessor

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def build_candidate_models(scale_pos_weight: float) -> dict[str, Any]:
    """Instantiate candidate estimators configured for severe class imbalance."""
    candidates: dict[str, Any] = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            C=1.0,
            random_state=RANDOM_SEED,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_SEED,
        ),
    }

    if HAS_XGBOOST:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=240,
            max_depth=4,
            learning_rate=0.06,
            min_child_weight=2,
            reg_lambda=2.0,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    else:
        candidates["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.07,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )

    return candidates


def _extract_feature_importances(pipeline: Pipeline, feature_names: list[str]) -> list[dict[str, Any]]:
    estimator = pipeline.named_steps["classifier"]
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        raw = np.ones(len(feature_names), dtype=float)

    total = float(raw.sum()) or 1.0
    normalized = raw / total
    items = [
        {"feature": name, "importance": round(float(score), 5)}
        for name, score in zip(feature_names, normalized)
    ]
    items.sort(key=lambda item: item["importance"], reverse=True)
    return items


def train_and_evaluate(
    dataset_path: Path | None = None,
    model_path: Path = MODEL_ARTIFACT_PATH,
    metrics_path: Path = METRICS_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Run full training, CV model selection, threshold tuning, and holdout evaluation."""
    df = load_dataset(dataset_path, generate_if_missing=True)
    X = df[RAW_FEATURES].copy()
    y = df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    n_pos = max(1, int((y_train == 1).sum()))
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos

    candidates = build_candidate_models(scale_pos_weight=scale_pos_weight)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    cv_results: dict[str, dict[str, Any]] = {}
    oof_probs_by_model: dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        oof_probs = np.zeros(len(X_train), dtype=float)
        for train_idx, val_idx in skf.split(X_train, y_train):
            fold_pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", clone(estimator)),
                ]
            )
            fold_pipe.fit(X_train.iloc[train_idx], y_train[train_idx])
            oof_probs[val_idx] = fold_pipe.predict_proba(X_train.iloc[val_idx])[:, 1]

        oof_probs_by_model[name] = oof_probs
        cv_results[name] = compute_classification_metrics(y_train, oof_probs, threshold=0.50)

    best_model_name = max(cv_results, key=lambda m: cv_results[m]["pr_auc"])
    best_oof_probs = oof_probs_by_model[best_model_name]
    tuned_threshold, threshold_sweep = tune_decision_threshold(y_train, best_oof_probs)

    # Fit winning pipeline on full training set
    best_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clone(candidates[best_model_name])),
        ]
    )
    best_pipeline.fit(X_train, y_train)

    # Evaluate once on unseen holdout test set
    test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics_tuned = compute_classification_metrics(y_test, test_probs, threshold=tuned_threshold)
    test_metrics_default = compute_classification_metrics(y_test, test_probs, threshold=0.50)
    curves = sample_curves(y_test, test_probs)
    importances = _extract_feature_importances(best_pipeline, MODEL_FEATURE_NAMES)

    # Compute baseline feature stats on training set for per-transaction explanation
    train_engineered = best_pipeline.named_steps["preprocessor"].named_steps["engineer"].transform(X_train)
    train_means = train_engineered.mean(axis=0).to_dict()
    train_stds = train_engineered.std(axis=0).replace(0.0, 1.0).to_dict()

    # Sample transactions from test set (legit + fraud) for quick UI presets
    fraud_indices = np.where(y_test == 1)[0]
    legit_indices = np.where(y_test == 0)[0]
    sample_fraud = X_test.iloc[fraud_indices[0]].to_dict() if len(fraud_indices) > 0 else X_test.iloc[0].to_dict()
    sample_legit = X_test.iloc[legit_indices[0]].to_dict() if len(legit_indices) > 0 else X_test.iloc[0].to_dict()

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_bundle = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "threshold": tuned_threshold,
        "feature_names": MODEL_FEATURE_NAMES,
        "feature_importances": importances,
        "train_feature_means": {k: float(v) for k, v in train_means.items()},
        "train_feature_stds": {k: float(v) for k, v in train_stds.items()},
        "sample_presets": {
            "fraud_sample": {k: round(float(v), 4) for k, v in sample_fraud.items()},
            "legit_sample": {k: round(float(v), 4) for k, v in sample_legit.items()},
        },
    }
    joblib.dump(artifact_bundle, model_path)

    metrics_payload = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": str(dataset_path or DEFAULT_DATASET_PATH),
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "fraud_rows": int(y.sum()),
            "fraud_rate": round(float(y.mean()), 6),
        },
        "selected_model": best_model_name,
        "tuned_threshold": tuned_threshold,
        "cv_comparison": cv_results,
        "test_metrics": test_metrics_tuned,
        "test_metrics_at_0_5": test_metrics_default,
        "threshold_sweep": threshold_sweep,
        "feature_importances": importances[:12],
        "curves": curves,
        "sample_presets": artifact_bundle["sample_presets"],
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Credit Card Fraud Detection models.")
    parser.add_argument("--data", type=Path, default=None, help="Optional path to creditcard CSV dataset.")
    parser.add_argument("--model-out", type=Path, default=MODEL_ARTIFACT_PATH, help="Model joblib output path.")
    parser.add_argument("--metrics-out", type=Path, default=METRICS_ARTIFACT_PATH, help="Metrics JSON output path.")
    args = parser.parse_args()

    metrics = train_and_evaluate(
        dataset_path=args.data,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
    )
    print(f"Selected model: {metrics['selected_model']} (tuned threshold={metrics['tuned_threshold']})")
    print(f"Holdout test metrics: {json.dumps(metrics['test_metrics'], indent=2)}")


if __name__ == "__main__":
    main()
