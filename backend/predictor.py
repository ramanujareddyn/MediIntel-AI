"""Clinical digital twin predictor.

This module provides a light-weight what-if risk estimator that accepts
partial patient inputs, fills safe defaults, and produces a readable risk
level for the simulator UI.
"""

from __future__ import annotations

from typing import Any, Dict, List

try:
    from backend.model import predict_heart_disease
except Exception:  # pragma: no cover - optional safety fallback
    predict_heart_disease = None


DEFAULT_PATIENT: Dict[str, Any] = {
    "age": 45,
    "sex": 1,
    "cp": 0,
    "trestbps": 120,
    "chol": 245,
    "fbs": 0,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 1,
    "ca": 0,
    "thal": 1,
    "glucose": 135,
}


def _coerce_int(value: Any, default: int) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except Exception:
        return default


def _coerce_float(value: Any, default: float) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _first_present(data: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = data.get(key)
        if value not in (None, ""):
            return value
    return None


def normalize_patient_data(patient_data: Dict[str, Any] | None) -> Dict[str, Any]:
    data = dict(patient_data or {})

    normalized = {
        "age": _coerce_int(_first_present(data, "age"), DEFAULT_PATIENT["age"]),
        "sex": _coerce_int(_first_present(data, "sex"), DEFAULT_PATIENT["sex"]),
        "cp": _coerce_int(_first_present(data, "cp"), DEFAULT_PATIENT["cp"]),
        "trestbps": _coerce_int(
            _first_present(data, "trestbps", "blood_pressure", "bp"),
            DEFAULT_PATIENT["trestbps"],
        ),
        "chol": _coerce_int(
            _first_present(data, "chol", "cholesterol"),
            DEFAULT_PATIENT["chol"],
        ),
        "fbs": _coerce_int(
            _first_present(data, "fbs", "fasting_blood_sugar"),
            DEFAULT_PATIENT["fbs"],
        ),
        "restecg": _coerce_int(_first_present(data, "restecg"), DEFAULT_PATIENT["restecg"]),
        "thalach": _coerce_int(
            _first_present(data, "thalach", "heart_rate", "max_heart_rate"),
            DEFAULT_PATIENT["thalach"],
        ),
        "exang": _coerce_int(_first_present(data, "exang"), DEFAULT_PATIENT["exang"]),
        "oldpeak": _coerce_float(_first_present(data, "oldpeak"), DEFAULT_PATIENT["oldpeak"]),
        "slope": _coerce_int(_first_present(data, "slope"), DEFAULT_PATIENT["slope"]),
        "ca": _coerce_int(_first_present(data, "ca", "num_vessels"), DEFAULT_PATIENT["ca"]),
        "thal": _coerce_int(_first_present(data, "thal"), DEFAULT_PATIENT["thal"]),
        "glucose": _coerce_int(
            _first_present(data, "glucose", "blood_sugar"),
            DEFAULT_PATIENT["glucose"],
        ),
    }

    return normalized


def _risk_factors(patient: Dict[str, Any]) -> List[str]:
    factors: List[str] = []

    if patient["age"] >= 55:
        factors.append("Age above 55")
    if patient["chol"] >= 240:
        factors.append("Elevated cholesterol")
    if patient["trestbps"] >= 140:
        factors.append("Elevated blood pressure")
    if patient["glucose"] >= 130 or patient["fbs"] == 1:
        factors.append("Elevated glucose")
    if patient["thalach"] <= 135:
        factors.append("Lower exercise heart rate")
    if patient["oldpeak"] >= 2.0:
        factors.append("ST depression")
    if patient["exang"] == 1:
        factors.append("Exercise angina present")
    if patient["ca"] >= 2:
        factors.append("Multiple vessels affected")
    if patient["thal"] in (2, 3):
        factors.append("Thal abnormality")

    return factors


def _risk_label(score: int) -> str:
    if score <= 1:
        return "Low"
    if score <= 3:
        return "Moderate"
    return "High"


def predict(patient_data: Dict[str, Any] | None) -> Dict[str, Any]:
    patient = normalize_patient_data(patient_data)
    factors = _risk_factors(patient)
    score = len(factors)
    label = _risk_label(score)

    model_prediction = None
    model_risk = "Unavailable"
    if predict_heart_disease is not None:
        features = [
            patient["age"],
            patient["sex"],
            patient["cp"],
            patient["trestbps"],
            patient["chol"],
            patient["fbs"],
            patient["restecg"],
            patient["thalach"],
            patient["exang"],
            patient["oldpeak"],
            patient["slope"],
            patient["ca"],
            patient["thal"],
        ]

        try:
            model_result = predict_heart_disease(features)
            model_prediction = int(model_result.get("prediction", 0))
            model_risk = str(model_result.get("risk", "Unavailable"))
        except Exception:
            model_prediction = None
            model_risk = "Unavailable"

    return {
        "prediction": label,
        "risk_score": score,
        "risk": label,
        "factors": factors,
        "patient": patient,
        "model_prediction": model_prediction,
        "model_risk": model_risk,
    }
