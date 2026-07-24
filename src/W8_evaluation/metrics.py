"""Metric computation for W8, factored out from the orchestration in evaluate.py.

Every metric here operates on the same generic schema every model's test
predictions are cached in (row_id, model, true_label, predicted_label,
proba_<class>...) — see W5's and W6's `test_predictions*.parquet` — so
adding a new model to the zoo never requires touching this module.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.exceptions import UndefinedMetricWarning


def _proba_matrix(df: pd.DataFrame, classes: list[str]) -> np.ndarray | None:
    cols = [f"proba_{c}" for c in classes]
    if not all(c in df.columns for c in cols):
        return None
    return df[cols].to_numpy(dtype=np.float64)


def classification_metrics(df: pd.DataFrame, classes: list[str]) -> dict:
    y_true = df["true_label"].to_numpy()
    y_pred = df["predicted_label"].to_numpy()

    accuracy = float(np.mean(y_true == y_pred))
    precision_macro = float(precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0))

    per_class = {}
    precisions = precision_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    recalls = recall_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    f1s = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    supports = [int(np.sum(y_true == c)) for c in classes]
    for i, c in enumerate(classes):
        per_class[c] = {
            "precision": float(precisions[i]), "recall": float(recalls[i]),
            "f1": float(f1s[i]), "support": supports[i],
        }

    cm = confusion_matrix(y_true, y_pred, labels=classes).tolist()

    proba = _proba_matrix(df, classes)
    roc_auc_macro = None
    if proba is not None and len(classes) > 1:
        try:
            y_true_idx = np.array([classes.index(c) for c in y_true])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UndefinedMetricWarning)
                score = roc_auc_score(y_true_idx, proba, multi_class="ovr", average="macro", labels=list(range(len(classes))))
            roc_auc_macro = float(score) if not np.isnan(score) else None
        except ValueError:
            roc_auc_macro = None

    return {
        "accuracy": accuracy, "precision_macro": precision_macro,
        "recall_macro": recall_macro, "f1_macro": f1_macro,
        "roc_auc_macro": roc_auc_macro, "per_class": per_class,
        "confusion_matrix": cm, "confusion_matrix_labels": classes,
        "n_test_examples": int(len(df)),
    }


def calibration_curve_multiclass(df: pd.DataFrame, classes: list[str], n_bins: int = 10) -> dict | None:
    """Reliability diagram data using max-softmax-confidence vs. correctness (standard multiclass calibration view)."""
    proba = _proba_matrix(df, classes)
    if proba is None:
        return None

    confidences = proba.max(axis=1)
    predicted = np.array([classes[i] for i in proba.argmax(axis=1)])
    correct = (predicted == df["true_label"].to_numpy()).astype(np.float64)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_confidence, bin_accuracy, bin_count = [], [], []
    for i in range(n_bins):
        mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1] if i < n_bins - 1 else confidences <= bin_edges[i + 1])
        if mask.sum() > 0:
            bin_confidence.append(float(confidences[mask].mean()))
            bin_accuracy.append(float(correct[mask].mean()))
            bin_count.append(int(mask.sum()))
        else:
            bin_confidence.append(float((bin_edges[i] + bin_edges[i + 1]) / 2))
            bin_accuracy.append(None)
            bin_count.append(0)

    ece = float(np.sum([
        (bin_count[i] / len(confidences)) * abs(bin_accuracy[i] - bin_confidence[i])
        for i in range(n_bins) if bin_accuracy[i] is not None
    ]))

    return {
        "bin_confidence": bin_confidence, "bin_accuracy": bin_accuracy,
        "bin_count": bin_count, "expected_calibration_error": ece,
    }
