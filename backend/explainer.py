"""SHAP-based explanation for the heart disease model.

The app is able to start even when optional heavy dependencies (like `shap`)
are not installed. In that case, we return a safe fallback explanation.
"""

from __future__ import annotations

import joblib
import pandas as pd

try:
    import shap  # type: ignore

    _SHAP_AVAILABLE = True
except ModuleNotFoundError:  # pragma: no cover
    shap = None  # type: ignore
    _SHAP_AVAILABLE = False


model = joblib.load("models/heart_model.pkl")


def _to_number(value):
    if value in (None, ""):
        return 0.0

    if isinstance(value, str) and "/" in value:
        value = value.split("/", 1)[0]

    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _prepare_patient_data(patient_data: dict) -> dict:
    numeric_data = {key: _to_number(value) for key, value in patient_data.items()}

    aliases = {
        "chol": numeric_data.get("cholesterol", 0.0),
        "trestbps": numeric_data.get("blood_pressure", 0.0),
        "fbs": 1.0 if numeric_data.get("glucose", 0.0) > 125 else 0.0,
    }

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None:
        return numeric_data

    return {feature: aliases.get(feature, numeric_data.get(feature, 0.0)) for feature in model_features}


def _get_background_data(df: pd.DataFrame) -> pd.DataFrame:
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None:
        return df

    try:
        background = pd.read_csv("data/heart.csv")
        if "target" in background.columns:
            background = background.drop(columns=["target"])
        background = background[list(model_features)]
        background = (
            background.apply(pd.to_numeric, errors="coerce").fillna(0.0)
        )
        return background
    except Exception:
        return pd.DataFrame([{feature: 0.0 for feature in model_features}])


def explain_prediction(patient_data: dict):
    """Return per-feature SHAP contribution values.

    If SHAP is not available, returns a deterministic fallback explanation.
    """

    df = pd.DataFrame([_prepare_patient_data(patient_data)])

    # Fallback path: don't crash the API if shap isn't installed.
    if not _SHAP_AVAILABLE:
        return {col: 0.0 for col in df.columns}

    background = _get_background_data(df)

    explainer = shap.LinearExplainer(  # type: ignore[attr-defined]
        model,
        background,
        feature_perturbation="interventional",
    )

    shap_values = explainer.shap_values(df)

    importance = {}
    for feature, value in zip(df.columns, shap_values[0]):
        importance[feature] = round(float(value), 4)

    return importance

