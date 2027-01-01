from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.evaluation.metrics import evaluate

try:  # pragma: no cover - optional dependency
    from xgboost import XGBClassifier  # type: ignore
except Exception:  # pragma: no cover
    XGBClassifier = None


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "heart.csv"
MODEL_PATH = ROOT_DIR / "models" / "heart_model.pkl"


def load_heart_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    if "target" not in df.columns:
        raise ValueError("The heart dataset must include a target column.")

    y = df["target"].astype(int)
    X = df.drop(columns=["target"]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X, y


def _holdout_split(
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X, y = load_heart_dataset()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def _candidate_models() -> List[tuple[str, Any, str]]:
    models: List[tuple[str, Any, str]] = [
        (
            "Logistic Regression",
            Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=2000,
                            solver="liblinear",
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "scikit-learn",
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
            ),
            "scikit-learn",
        ),
    ]

    if XGBClassifier is not None:
        models.append(
            (
                "XGBoost",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0,
                ),
                "xgboost",
            )
        )
    else:
        models.append(
            (
                "XGBoost",
                GradientBoostingClassifier(random_state=42),
                "fallback:GradientBoosting",
            )
        )

    return models


def _prediction_scores(model: Any, X_test: pd.DataFrame, y_pred: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        try:
            probabilities = np.asarray(model.predict_proba(X_test))
            if probabilities.ndim == 2 and probabilities.shape[1] > 1:
                classes = list(getattr(model, "classes_", []) or [])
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

    try:
        return np.asarray(y_pred, dtype=float)
    except Exception:
        return None


@lru_cache(maxsize=1)
def benchmark_models(
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = _holdout_split(test_size=test_size, random_state=random_state)

    results: List[Dict[str, Any]] = []
    for name, model, implementation in _candidate_models():
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        results.append(
            {
                "model": name,
                "implementation": implementation,
                **metrics,
            }
        )

    results.sort(
        key=lambda row: (
            float(row.get("accuracy", 0.0)),
            float(row.get("roc_auc") or 0.0),
        ),
        reverse=True,
    )

    best_model = results[0] if results else {}

    return {
        "dataset": {
            "name": "UCI Heart Disease",
            "samples": int(len(X_train) + len(X_test)),
            "features": list(X_train.columns),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
        "results": results,
        "comparison": {row["model"]: row["accuracy"] for row in results},
        "best_model": best_model,
    }


@lru_cache(maxsize=1)
def evaluate_reference_model(
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = _holdout_split(
        test_size=test_size,
        random_state=random_state,
    )
    model = joblib.load(MODEL_PATH)
    metrics = evaluate(model, X_test, y_test)

    return {
        "model": "Deployed Heart Model",
        "implementation": "joblib",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        **metrics,
    }


@lru_cache(maxsize=1)
def reference_evaluation_artifacts(
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = _holdout_split(
        test_size=test_size,
        random_state=random_state,
    )
    model = joblib.load(MODEL_PATH)
    y_pred = np.asarray(model.predict(X_test))
    y_score = _prediction_scores(model, X_test, y_pred)

    return {
        "model": model,
        "X_train": X_train.copy(),
        "X_test": X_test.copy(),
        "y_train": y_train.copy(),
        "y_test": y_test.copy(),
        "y_pred": y_pred.copy(),
        "y_score": None if y_score is None else np.asarray(y_score).copy(),
        "feature_names": list(X_test.columns),
        "test_size": test_size,
        "random_state": random_state,
    }
