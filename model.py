"""Training, evaluation and inference for the linear SVM pipeline."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .schema import FEATURES, TARGET, mark_missing_measurements, validate_features


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("mark_missing", FunctionTransformer(mark_missing_measurements, validate=False)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="linear", C=1.0)),
    ])


def evaluate(model: Pipeline, x: pd.DataFrame, y: pd.Series) -> dict:
    predictions = model.predict(x)
    scores = model.decision_function(x)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(data: pd.DataFrame, seed: int = 42) -> tuple[Pipeline, dict]:
    if TARGET not in data:
        raise ValueError(f"Dataset must contain {TARGET}.")
    x = validate_features(data.drop(columns=[TARGET]))
    y = pd.to_numeric(data[TARGET], errors="raise")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Outcome must contain both binary classes 0 and 1.")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=seed,
    )
    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    report = {
        "seed": seed, "test_fraction": 0.2,
        "training_rows": len(x_train), "test_rows": len(x_test),
        "features": list(FEATURES), "model": "SVC(kernel=linear, C=1.0)",
        "sklearn_version": sklearn.__version__,
        "test_metrics": evaluate(pipeline, x_test, y_test),
    }
    return pipeline, report


def save_artifacts(model: Pipeline, report: dict, model_path: Path, report_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def predict(model: Pipeline, values: dict) -> dict:
    row = validate_features(pd.DataFrame([values]))
    prediction = int(model.predict(row)[0])
    return {
        "model_class": prediction,
        "label": "Positive class" if prediction else "Negative class",
        "notice": "Educational model output only. This is not a medical diagnosis.",
    }
