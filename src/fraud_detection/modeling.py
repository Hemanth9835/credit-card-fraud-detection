"""Fitted pipelines, evaluation, and scoring for the fraud detection project."""

from time import perf_counter_ns

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .schema import validate_features


def build_pipeline(algorithm: str, seed: int, *, logistic_c: float = 1.0) -> Pipeline:
    """Create the unfitted preprocessing and classifier pair for a candidate."""
    if algorithm == "logistic_regression":
        return Pipeline([
            ("preprocessing", StandardScaler()),
            ("classifier", LogisticRegression(C=logistic_c, solver="lbfgs", max_iter=200, random_state=seed)),
        ])
    if algorithm == "random_forest":
        return Pipeline([
            ("preprocessing", FunctionTransformer()),
            ("classifier", RandomForestClassifier(n_estimators=48, max_depth=12, n_jobs=1, random_state=seed)),
        ])
    raise ValueError(f"Unknown model algorithm: {algorithm}")


def _positive_class_index(pipeline: Pipeline) -> int:
    classes = list(pipeline.classes_)
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError("The fitted pipeline must recognize legitimate class 0 and fraud class 1")
    return classes.index(1)


def fraud_scores(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Score the validated named transaction features in the recorded order."""
    validate_features(features)
    class_index = _positive_class_index(pipeline)
    return pipeline.predict_proba(features)[:, class_index]


def _validated_scores(scores: ArrayLike) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Fraud scores must be a nonempty one-dimensional sequence")
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Fraud scores must be finite and between zero and one")
    return values


def _validated_labels(labels: ArrayLike, n_scores: int) -> np.ndarray:
    values = np.asarray(labels)
    if values.shape != (n_scores,) or not np.isin(values, [0, 1]).all():
        raise ValueError("Binary Class labels must align with the fraud scores")
    return values


def classify_scores(scores: ArrayLike, threshold: float) -> np.ndarray:
    """Apply the frozen operating threshold, including scores on its boundary."""
    if not 0 <= threshold <= 1:
        raise ValueError("The fraud threshold must be between zero and one")
    return (_validated_scores(scores) >= threshold).astype(np.uint8)


def evaluate_scores(labels: ArrayLike, scores: ArrayLike, threshold: float) -> dict:
    """Calculate discrimination and decision metrics, with explicit class support."""
    scores = _validated_scores(scores)
    labels = _validated_labels(labels, scores.size)
    predicted = classify_scores(scores, threshold).astype(bool)
    positive = labels == 1
    n_positives = int(positive.sum())
    n_alerts = int(predicted.sum())
    true_positives = int(np.count_nonzero(predicted & positive))
    false_positives = n_alerts - true_positives
    false_negatives = n_positives - true_positives
    true_negatives = len(labels) - true_positives - false_positives - false_negatives
    f1_denominator = n_positives + n_alerts
    both_classes = 0 < n_positives < len(labels)

    return {
        "rows": len(labels),
        "fraud_count": n_positives,
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(labels, scores)) if n_positives else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "precision": true_positives / n_alerts if n_alerts else None,
        "recall": true_positives / n_positives if n_positives else None,
        "f1": 2 * true_positives / f1_denominator if f1_denominator else None,
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "tn": true_negatives,
        "alert_rate": n_alerts / len(labels),
        "false_positives_per_10000": 10000 * false_positives / len(labels),
    }


def choose_threshold(
    labels: ArrayLike, scores: ArrayLike, *, min_recall: float, min_precision: float
) -> float | None:
    """Maximize validation F1 within the gates, preferring precision then threshold on ties."""
    if not (0 <= min_recall <= 1 and 0 <= min_precision <= 1):
        raise ValueError("Validation precision and recall gates must be between zero and one")
    scores = _validated_scores(scores)
    labels = _validated_labels(labels, scores.size)
    if np.unique(labels).size != 2:
        raise ValueError("Validation requires both legitimate and fraudulent Class labels")

    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The last curve point describes no alerts and has no corresponding score threshold.
    precision = precision[:-1]
    recall = recall[:-1]
    eligible = np.flatnonzero((precision >= min_precision) & (recall >= min_recall))
    if eligible.size == 0:
        return None

    eligible_precision = precision[eligible]
    eligible_recall = recall[eligible]
    denominator = eligible_precision + eligible_recall
    f1 = np.divide(
        2 * eligible_precision * eligible_recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    best = np.lexsort((thresholds[eligible], eligible_precision, f1))[-1]
    return float(thresholds[eligible[best]])


def benchmark_latency(
    pipeline: Pipeline, features: pd.DataFrame, *, warmup: int = 10, samples: int = 100
) -> dict:
    """Measure serial singleton scoring time with prepared validation DataFrames."""
    if warmup < 0 or samples <= 0:
        raise ValueError("Warmup must be nonnegative and samples must be positive")
    validate_features(features)
    class_index = _positive_class_index(pipeline)
    records = [features.iloc[[index % len(features)]] for index in range(warmup + samples)]
    for record in records[:warmup]:
        pipeline.predict_proba(record)[:, class_index]

    durations_ms = []
    for record in records[warmup:]:
        start = perf_counter_ns()
        pipeline.predict_proba(record)[:, class_index]
        durations_ms.append((perf_counter_ns() - start) / 1_000_000)
    p50, p95, p99 = np.percentile(durations_ms, [50, 95, 99])
    return {"p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99), "warmup": warmup, "samples": samples}
