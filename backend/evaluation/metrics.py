from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _coerce_array(values: Any) -> np.ndarray:
    if values is None:
        return np.asarray([])
    try:
        return np.asarray(values)
    except Exception:
        return np.asarray(list(values))


def _prediction_scores(model: Any, X_test: Any, y_pred: Sequence[Any]) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        try:
            probabilities = np.asarray(model.predict_proba(X_test))
            if probabilities.ndim == 2 and probabilities.shape[1] > 1:
                classes = getattr(model, "classes_", None)
                if classes is not None:
                    classes = list(classes)
                    if 1 in classes:
                        return probabilities[:, classes.index(1)]
                return probabilities[:, -1]
            if probabilities.ndim == 1:
                return probabilities
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            scores = np.asarray(model.decision_function(X_test))
            if scores.ndim == 1:
                return scores
            if scores.ndim == 2 and scores.shape[1] > 1:
                return scores[:, -1]
        except Exception:
            pass

    if y_pred is not None:
        try:
            return np.asarray(y_pred, dtype=float)
        except Exception:
            return None

    return None


def _probability_like_scores(values: Sequence[Any] | None) -> np.ndarray | None:
    """Return scores that are safe to treat like probabilities.

    Some classifiers expose calibrated probabilities, while others only expose
    raw decision margins. Brier score requires probability-like values, so we
    squash out-of-range scores through a sigmoid fallback and clip the final
    output to [0, 1].
    """

    if values is None:
        return None

    try:
        array = np.asarray(values, dtype=float)
    except Exception:
        return None

    if array.size == 0:
        return None

    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return None

    if finite.min() < 0.0 or finite.max() > 1.0:
        array = 1.0 / (1.0 + np.exp(-np.clip(array, -20.0, 20.0)))

    return np.clip(array, 0.0, 1.0)


def evaluate(model: Any, X_test: Any, y_test: Any) -> dict[str, Any]:
    """Evaluate a classifier on a holdout split.

    The helper is intentionally defensive so the research dashboard still
    renders when the model does not expose probabilities or the input data
    is partially malformed.
    """

    y_true = _coerce_array(y_test)
    if y_true.size == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "roc_auc": None,
            "samples": 0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }

    try:
        y_pred = _coerce_array(model.predict(X_test))
    except Exception:
        y_pred = np.zeros_like(y_true)

    average = "binary" if len(np.unique(y_true)) <= 2 else "macro"

    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(
            float(precision_score(y_true, y_pred, average=average, zero_division=0)),
            4,
        ),
        "recall": round(
            float(recall_score(y_true, y_pred, average=average, zero_division=0)),
            4,
        ),
        "f1": round(float(f1_score(y_true, y_pred, average=average, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "samples": int(y_true.size),
    }

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    metrics["confusion_matrix"] = matrix.tolist()

    if matrix.shape == (2, 2):
        tn, fp, fn, tp = matrix.ravel()
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        metrics["specificity"] = round(float(specificity), 4)
    else:
        metrics["specificity"] = None

    score_values = _prediction_scores(model, X_test, y_pred)
    if score_values is not None:
        probability_scores = _probability_like_scores(score_values)
        try:
            if len(np.unique(y_true)) > 1:
                if score_values.ndim == 1:
                    metrics["roc_auc"] = round(float(roc_auc_score(y_true, score_values)), 4)
                else:
                    metrics["roc_auc"] = round(
                        float(roc_auc_score(y_true, score_values, multi_class="ovr")),
                        4,
                    )
            else:
                metrics["roc_auc"] = None
            try:
                if probability_scores is not None:
                    metrics["brier_score"] = round(
                        float(brier_score_loss(y_true, probability_scores)),
                        4,
                    )
                else:
                    metrics["brier_score"] = None
            except Exception:
                metrics["brier_score"] = None
        except Exception:
            metrics["roc_auc"] = None
            metrics["brier_score"] = None
    else:
        metrics["roc_auc"] = None
        metrics["brier_score"] = None

    return metrics
