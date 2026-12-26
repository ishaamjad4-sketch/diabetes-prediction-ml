"""Input schema shared by training and inference."""
import numpy as np
import pandas as pd

FEATURES = (
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
)
TARGET = "Outcome"
# In this dataset, zero in these measurements represents missing data.
ZERO_AS_MISSING = ("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return numeric columns in the canonical order, rejecting invalid inputs."""
    missing = set(FEATURES) - set(frame.columns)
    extra = set(frame.columns) - set(FEATURES)
    if missing or extra:
        raise ValueError(f"Feature mismatch. Missing: {sorted(missing)}; extra: {sorted(extra)}")
    result = frame.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="raise")
    if np.isinf(result.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values are not supported.")
    if (result < 0).any().any():
        raise ValueError("Feature values must be non-negative.")
    return result


def mark_missing_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Mark dataset-specific zero placeholders before training-only imputation."""
    result = validate_features(frame).astype(float)
    result.loc[:, list(ZERO_AS_MISSING)] = result.loc[:, list(ZERO_AS_MISSING)].replace(0, np.nan)
    return result
