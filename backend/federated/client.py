from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


FEATURE_NAMES = ("cholesterol", "glucose", "risk_score")
FEATURE_SCALE = np.array([400.0, 300.0, 2.0], dtype=float)
CLASS_NAMES = ("Low", "Moderate", "High")
CLASS_TO_INDEX = {"low": 0, "moderate": 1, "high": 2}
INDEX_TO_CLASS = {index: label for index, label in enumerate(CLASS_NAMES)}


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except Exception:
        return default


def encode_risk_level(value: Any, risk_score: Any = None) -> int:
    normalized = str(value or "").strip().lower()
    if normalized in CLASS_TO_INDEX:
        return CLASS_TO_INDEX[normalized]

    numeric_source = risk_score if risk_score not in (None, "") else value
    try:
        score = int(float(numeric_source))
    except Exception:
        return CLASS_TO_INDEX["moderate"]

    if score <= 0:
        return CLASS_TO_INDEX["low"]
    if score == 1:
        return CLASS_TO_INDEX["moderate"]
    return CLASS_TO_INDEX["high"]


def _normalize_feature_vector(record: Dict[str, Any]) -> np.ndarray:
    cholesterol = _coerce_float(
        record.get("cholesterol", record.get("chol", 0))
    )
    glucose = _coerce_float(
        record.get("glucose", record.get("blood_sugar", 0))
    )
    risk_score = _coerce_float(record.get("risk_score", 0))

    values = np.array([cholesterol, glucose, risk_score], dtype=float)
    return values / FEATURE_SCALE


def build_training_batch(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(records or [])
    features: list[np.ndarray] = []
    labels: list[int] = []

    for row in rows:
        features.append(_normalize_feature_vector(row))
        labels.append(
            encode_risk_level(
                row.get("risk_level"),
                row.get("risk_score"),
            )
        )

    if features:
        X_train = np.vstack(features).astype(float)
    else:
        X_train = np.empty((0, len(FEATURE_NAMES)), dtype=float)

    y_train = np.asarray(labels, dtype=int)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "feature_names": list(FEATURE_NAMES),
        "class_names": list(CLASS_NAMES),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return logits

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def predict_with_model(
    X: Sequence[Sequence[float]] | np.ndarray,
    coef: Sequence[Sequence[float]] | np.ndarray,
    intercept: Sequence[float] | np.ndarray,
):
    features = np.asarray(X, dtype=float)
    if features.ndim == 1:
        features = features.reshape(1, -1)

    weights = np.asarray(coef, dtype=float)
    bias = np.asarray(intercept, dtype=float)

    if features.size == 0 or weights.size == 0 or bias.size == 0:
        return np.empty((0, len(CLASS_NAMES))), np.array([], dtype=int)

    logits = features @ weights.T + bias
    probabilities = _softmax(logits)
    predictions = np.argmax(probabilities, axis=1)
    return probabilities, predictions


def train_local_model(data):
    X_train = np.asarray(data.get("X_train", []), dtype=float)
    y_train = np.asarray(data.get("y_train", []), dtype=int).reshape(-1)
    feature_names = list(data.get("feature_names", FEATURE_NAMES))
    epochs = max(1, int(data.get("epochs", 200)))
    learning_rate = float(data.get("learning_rate", 0.5))
    reg_strength = float(data.get("reg_strength", 0.001))

    if X_train.ndim == 1 and X_train.size:
        X_train = X_train.reshape(1, -1)

    if X_train.size == 0 or y_train.size == 0:
        return {
            "coef_": np.zeros((len(CLASS_NAMES), len(feature_names)), dtype=float).tolist(),
            "intercept_": np.zeros(len(CLASS_NAMES), dtype=float).tolist(),
            "classes_": list(range(len(CLASS_NAMES))),
            "feature_names": feature_names,
            "sample_count": 0,
            "local_accuracy": 0.0,
            "local_loss": 0.0,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "status": "insufficient_data",
        }

    n_samples, n_features = X_train.shape
    num_classes = max(
        len(CLASS_NAMES),
        int(y_train.max()) + 1 if y_train.size else len(CLASS_NAMES),
    )

    weights = np.zeros((num_classes, n_features), dtype=float)
    bias = np.zeros(num_classes, dtype=float)
    y_one_hot = np.eye(num_classes, dtype=float)[y_train]

    for _ in range(epochs):
        logits = X_train @ weights.T + bias
        probabilities = _softmax(logits)
        error = probabilities - y_one_hot
        grad_w = (error.T @ X_train) / n_samples + reg_strength * weights
        grad_b = error.mean(axis=0)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    final_logits = X_train @ weights.T + bias
    final_probabilities = _softmax(final_logits)
    predictions = np.argmax(final_probabilities, axis=1)
    accuracy = float(np.mean(predictions == y_train)) if y_train.size else 0.0
    loss = float(
        -np.mean(
            np.log(final_probabilities[np.arange(n_samples), y_train] + 1e-9)
        )
    )

    return {
        "coef_": weights.tolist(),
        "intercept_": bias.tolist(),
        "classes_": list(range(num_classes)),
        "feature_names": feature_names,
        "sample_count": int(n_samples),
        "local_accuracy": round(accuracy * 100.0, 2),
        "local_loss": round(loss, 4),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "status": "trained",
    }

