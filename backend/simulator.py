"""Clinical digital twin simulation helpers."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from backend.predictor import DEFAULT_PATIENT, normalize_patient_data, predict

_FIELD_ALIASES = {
    "blood_pressure": "trestbps",
    "bp": "trestbps",
    "cholesterol": "chol",
    "blood_sugar": "glucose",
    "glucose_level": "glucose",
    "heart_rate": "thalach",
    "max_heart_rate": "thalach",
    "fasting_blood_sugar": "fbs",
}

_METADATA_KEYS = {
    "current_patient",
    "baseline",
    "current",
    "scenario_patient",
    "scenario",
    "what_if",
    "target",
    "simulated_patient",
    "changes",
    "adjustments",
    "deltas",
}

_ACTION_GUIDANCE = {
    "Elevated cholesterol": (
        "Aim for cholesterol below 200 with diet, exercise, and medication adherence."
    ),
    "Elevated blood pressure": (
        "Target resting blood pressure below 140 with salt reduction, activity, and treatment."
    ),
    "Elevated glucose": (
        "Improve glucose control with nutrition, activity, and follow-up."
    ),
    "Lower exercise heart rate": (
        "Improve conditioning and discuss exercise tolerance with a clinician."
    ),
    "ST depression": (
        "Review ischemic symptoms and follow up on cardiac testing."
    ),
    "Exercise angina present": (
        "Avoid overexertion and assess chest pain triggers."
    ),
    "Multiple vessels affected": (
        "Escalate cardiovascular management and review specialist follow-up."
    ),
    "Thal abnormality": (
        "Review cardiac imaging or specialist findings if this remains abnormal."
    ),
}

_PATIENT_BOUNDS = {
    "age": (18, 100),
    "sex": (0, 1),
    "cp": (0, 3),
    "trestbps": (80, 220),
    "chol": (100, 400),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "thalach": (50, 250),
    "exang": (0, 1),
    "oldpeak": (0.0, 10.0),
    "slope": (0, 2),
    "ca": (0, 4),
    "thal": (0, 3),
    "glucose": (60, 300),
}


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _canonical_field_name(raw_key: str) -> str:
    key = str(raw_key).strip()
    if key.endswith("_delta"):
        key = key[: -len("_delta")]
    return _FIELD_ALIASES.get(key, key)


def _normalized_patient(patient_data: Dict[str, Any] | None) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(DEFAULT_PATIENT)
    if isinstance(patient_data, dict):
        merged.update(patient_data)

    normalized = normalize_patient_data(merged)
    for key, (low, high) in _PATIENT_BOUNDS.items():
        try:
            value = float(normalized.get(key, low))
            value = max(low, min(high, value))
            normalized[key] = round(value, 1) if key == "oldpeak" else int(value)
        except Exception:
            continue

    return normalized


def _extract_section(payload: Dict[str, Any], keys: Iterable[str]) -> Dict[str, Any] | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return None


def _build_baseline(payload: Dict[str, Any]) -> Dict[str, Any]:
    baseline_section = _extract_section(payload, ("current_patient", "baseline", "current"))
    if baseline_section is not None:
        return _normalized_patient(baseline_section)

    flat_patient = {
        key: value
        for key, value in payload.items()
        if key not in _METADATA_KEYS
    }
    if flat_patient:
        return _normalized_patient(flat_patient)

    return _normalized_patient(DEFAULT_PATIENT)


def _apply_changes(base_patient: Dict[str, Any], changes: Dict[str, Any]) -> Dict[str, Any]:
    scenario = dict(base_patient)

    for raw_key, raw_value in changes.items():
        key = _canonical_field_name(raw_key)
        if key not in scenario:
            continue

        delta = _coerce_float(raw_value, 0.0)
        scenario[key] = _coerce_float(scenario.get(key, 0.0), 0.0) + delta

    return _normalized_patient(scenario)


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


def _build_suggestions(
    current: Dict[str, Any],
    simulated: Dict[str, Any],
    simulated_factors: List[str],
    removed_factors: List[str],
) -> List[str]:
    suggestions: List[str] = []

    if removed_factors:
        suggestions.append(
            "Scenario removed these active risk drivers: " + ", ".join(removed_factors) + "."
        )

    for factor in simulated_factors:
        guidance = _ACTION_GUIDANCE.get(factor)
        if guidance:
            suggestions.append(guidance)

    if current["chol"] > 200 and simulated["chol"] < current["chol"]:
        suggestions.append(
            f"Cholesterol dropped from {current['chol']} to {simulated['chol']}, which is a strong improvement."
        )
    elif current["chol"] > 200 and simulated["chol"] >= current["chol"]:
        suggestions.append("Lower cholesterol further to move the simulation toward a lower risk band.")

    if current["trestbps"] >= 140 and simulated["trestbps"] < current["trestbps"]:
        suggestions.append(
            f"Blood pressure improved from {current['trestbps']} to {simulated['trestbps']}."
        )
    elif current["trestbps"] >= 140 and simulated["trestbps"] >= current["trestbps"]:
        suggestions.append("Lower blood pressure further to reduce cardiovascular strain.")

    if current["glucose"] >= 130 and simulated["glucose"] < current["glucose"]:
        suggestions.append(
            f"Glucose improved from {current['glucose']} to {simulated['glucose']}."
        )
    elif current["glucose"] >= 130 and simulated["glucose"] >= current["glucose"]:
        suggestions.append("Improve glucose control to reduce metabolic risk.")

    if not suggestions:
        suggestions.append("No major active risk factors were detected in this scenario.")

    return list(dict.fromkeys(suggestions))


def simulate_patient(patient_data: Dict[str, Any] | None) -> Dict[str, Any]:
    """Return a current-versus-what-if simulation result."""

    payload = dict(patient_data or {})
    current_patient = _build_baseline(payload)

    scenario_section = _extract_section(
        payload,
        ("scenario_patient", "scenario", "what_if", "target", "simulated_patient"),
    )
    changes_section = _extract_section(payload, ("changes", "adjustments", "deltas"))

    if scenario_section is not None:
        simulated_patient = _normalized_patient({**current_patient, **scenario_section})
    elif changes_section is not None:
        simulated_patient = _apply_changes(current_patient, changes_section)
    else:
        simulated_patient = dict(current_patient)

    current_prediction = predict(current_patient)
    simulated_prediction = predict(simulated_patient)

    current_score = int(current_prediction.get("risk_score", 0))
    simulated_score = int(simulated_prediction.get("risk_score", 0))
    score_delta = simulated_score - current_score

    if current_score == 0:
        improvement_percent = 0.0 if simulated_score == 0 else -100.0
    else:
        improvement_percent = round(((current_score - simulated_score) / current_score) * 100.0, 1)

    if simulated_score < current_score:
        change_label = "Improved"
    elif simulated_score > current_score:
        change_label = "Worsened"
    else:
        change_label = "Unchanged"

    current_factors = list(current_prediction.get("factors", []) or [])
    simulated_factors = list(simulated_prediction.get("factors", []) or [])
    removed_factors = [factor for factor in current_factors if factor not in simulated_factors]
    new_factors = [factor for factor in simulated_factors if factor not in current_factors]
    suggestions = _build_suggestions(
        current_patient,
        simulated_patient,
        simulated_factors,
        removed_factors,
    )

    return {
        "prediction": simulated_prediction.get("prediction", "Unknown"),
        "risk": simulated_prediction.get("risk", "Unknown"),
        "current_prediction": current_prediction.get("prediction", "Unknown"),
        "current_risk": current_prediction.get("risk", "Unknown"),
        "current_risk_score": current_score,
        "current_factors": current_factors,
        "simulated_prediction": simulated_prediction.get("prediction", "Unknown"),
        "simulated_risk": simulated_prediction.get("risk", "Unknown"),
        "simulated_risk_score": simulated_score,
        "simulated_factors": simulated_factors,
        "risk_score_delta": score_delta,
        "risk_improvement_percent": improvement_percent,
        "risk_change_label": change_label,
        "current_patient": current_patient,
        "simulated_patient": simulated_patient,
        "removed_factors": removed_factors,
        "new_factors": new_factors,
        "suggestions": suggestions,
        "recommendations": suggestions,
        "summary": (
            f"Current risk {current_prediction.get('prediction', 'Unknown')} -> "
            f"simulated risk {simulated_prediction.get('prediction', 'Unknown')}."
        ),
    }
