"""Evaluation metrics, threshold optimization, and curve serialization."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalance-aware classification metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def tune_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.35,
    beta: float = 1.5,
) -> tuple[float, list[dict[str, float]]]:
    """Find the probability threshold maximizing F-beta score on out-of-fold probabilities."""
    thresholds = np.unique(
        np.concatenate([np.linspace(0.05, 0.90, 18), np.linspace(0.92, 0.99, 8)])
    )
    sweep: list[dict[str, float]] = []

    best_threshold = 0.50
    best_score = -1.0

    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        f_beta = float(fbeta_score(y_true, y_pred, beta=beta, zero_division=0))

        sweep.append(
            {
                "threshold": round(float(thresh), 3),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "f_beta": round(f_beta, 4),
            }
        )

        if prec >= min_precision and f_beta > best_score:
            best_score = f_beta
            best_threshold = float(thresh)

    # Fallback if no threshold hits min_precision
    if best_score < 0:
        best_entry = max(sweep, key=lambda row: row["f1"])
        best_threshold = float(best_entry["threshold"])

    return round(best_threshold, 4), sweep


def sample_curves(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 60) -> dict[str, list[dict[str, float]]]:
    """Return downsampled PR and ROC curve points for lightweight dashboard rendering."""
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    fprs, tprs, _ = roc_curve(y_true, y_prob)

    def _downsample(xs: np.ndarray, ys: np.ndarray, x_key: str, y_key: str) -> list[dict[str, float]]:
        if len(xs) <= max_points:
            indices = np.arange(len(xs))
        else:
            indices = np.unique(np.linspace(0, len(xs) - 1, max_points, dtype=int))
        return [{x_key: round(float(xs[i]), 4), y_key: round(float(ys[i]), 4)} for i in indices]

    return {
        "pr_curve": _downsample(recalls, precisions, "recall", "precision"),
        "roc_curve": _downsample(fprs, tprs, "fpr", "tpr"),
    }
