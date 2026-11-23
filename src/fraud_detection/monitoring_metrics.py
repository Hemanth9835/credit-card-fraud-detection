"""Measure drift and labeled performance for one set of stream records."""

import numpy as np

from .modeling import classify_scores, evaluate_scores
from .schema import FEATURE_COLUMNS, validate_features


DRIFT_FEATURES = FEATURE_COLUMNS[1:]
UNDEFINED_REASONS = {
    "precision": "No fraud alerts among labeled records.",
    "recall": "No fraud labels.",
    "f1": "No fraud labels or fraud alerts among labeled records.",
    "average_precision": "No fraud labels.",
    "roc_auc": "Both label classes are required.",
    "alert_rate": "No joined labels.",
    "false_positives_per_10000": "No joined labels.",
}


def empirical_ks(first, second):
    """Return the maximum difference between the two empirical CDFs."""
    first, second = np.sort(first), np.sort(second)
    points = np.concatenate((first, second))
    first_counts = np.searchsorted(first, points, side="right")
    second_counts = np.searchsorted(second, points, side="right")
    distance = np.abs(first_counts * len(second) - second_counts * len(first))
    return float(distance.max() / (len(first) * len(second)))


def evaluate_window(frame, reference, reference_scores, threshold, *, drift_threshold, min_frauds):
    """Compare all predictions to the reference and evaluate joined labels."""
    validate_features(frame.loc[:, list(FEATURE_COLUMNS)])
    validate_features(reference)
    if not 0 <= drift_threshold <= 1 or min_frauds < 1:
        raise ValueError("Expected a drift threshold in [0, 1] and positive minimum fraud support")

    decisions = classify_scores(frame["fraud_score"], threshold)
    reference_decisions = classify_scores(reference_scores, threshold)
    if len(reference_decisions) != len(reference):
        raise ValueError("Reference scores and features must have the same length")
    if not np.array_equal(decisions, frame["decision"]):
        raise ValueError("Stored decisions disagree with the frozen threshold")

    feature_ks = {column: empirical_ks(frame[column], reference[column]) for column in DRIFT_FEATURES}
    labeled = frame.loc[frame["class_label"].notna()]
    if labeled.empty:
        performance = dict.fromkeys(UNDEFINED_REASONS)
        performance.update(rows=0, fraud_count=0, threshold=float(threshold), tp=0, fp=0, fn=0, tn=0)
    else:
        performance = evaluate_scores(labeled["class_label"], labeled["fraud_score"], threshold)

    warnings = []
    if len(labeled) < len(frame):
        warnings.append(f"Only {len(labeled)} of {len(frame)} labels have joined.")
    if performance["fraud_count"] < min_frauds:
        warnings.append(f"Fraud support is {performance['fraud_count']}, below {min_frauds}.")
    undefined_metrics = {
        metric: "No joined labels." if labeled.empty else reason
        for metric, reason in UNDEFINED_REASONS.items() if performance[metric] is None
    }

    return {
        "record_count": len(frame),
        "labeled_count": len(labeled),
        "label_coverage": len(labeled) / len(frame),
        "feature_ks": feature_ks,
        "drift_alert": any(distance > drift_threshold for distance in feature_ks.values()),
        "time_ks": empirical_ks(frame["Time"], reference["Time"]),
        "score_ks": empirical_ks(frame["fraud_score"], reference_scores),
        "alert_rate": float(decisions.mean()),
        "reference_alert_rate": float(reference_decisions.mean()),
        "performance": performance,
        "warnings": warnings,
        "undefined_metrics": undefined_metrics,
    }
