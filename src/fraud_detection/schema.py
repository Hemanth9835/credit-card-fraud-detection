"""Shared feature contract for the credit-card dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


FEATURE_COLUMNS = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
LABEL_COLUMN = "Class"
LABELED_COLUMNS = (*FEATURE_COLUMNS, LABEL_COLUMN)


def validate_features(frame: pd.DataFrame) -> None:
    """Require the 30 ordered predictors and valid, finite numeric values."""
    if tuple(frame.columns) != FEATURE_COLUMNS:
        raise ValueError("Expected Time, V1–V28, and Amount in that order")
    if frame.empty:
        raise ValueError("The dataset must contain at least one transaction")

    for column, dtype in frame.dtypes.items():
        if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
            raise ValueError(f"{column} must contain real numeric values")
    if not np.isfinite(frame.to_numpy(dtype=np.float64, na_value=np.nan)).all():
        raise ValueError("Predictors must be finite and contain no missing values")
    if frame["Time"].lt(0).any() or frame["Amount"].lt(0).any():
        raise ValueError("Time and Amount must be nonnegative")


def separate_features_and_labels(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate a labeled frame and return predictors and labels separately."""
    if tuple(frame.columns) != LABELED_COLUMNS:
        raise ValueError("Expected ordered feature columns followed by Class")
    features = frame.loc[:, list(FEATURE_COLUMNS)]
    validate_features(features)
    labels = frame[LABEL_COLUMN]
    if (
        not is_numeric_dtype(labels.dtype)
        or is_bool_dtype(labels.dtype)
        or is_complex_dtype(labels.dtype)
        or not labels.isin([0, 1]).all()
    ):
        raise ValueError("Class must contain only numeric labels 0 and 1")
    return features, labels


def read_labeled_csv(path: Path) -> pd.DataFrame:
    """Read and validate a labeled CSV without rounding predictor values."""
    frame = pd.read_csv(path, float_precision="round_trip")
    separate_features_and_labels(frame)
    return frame
