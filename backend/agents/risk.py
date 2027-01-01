from __future__ import annotations

from typing import Any


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def risk_agent(risk_level, entities=None):
    entities = entities or {}

    messages = [
        f"Predicted risk: {risk_level}"
    ]

    concerns = []

    cholesterol = _coerce_float(
        entities.get("cholesterol", entities.get("chol", 0))
    )
    glucose = _coerce_float(
        entities.get("glucose", entities.get("blood_sugar", 0))
    )
    blood_pressure = _coerce_float(
        entities.get("blood_pressure", entities.get("trestbps", entities.get("bp", 0)))
    )

    if cholesterol > 240:
        concerns.append("cholesterol remains elevated")

    if blood_pressure > 140:
        concerns.append("blood pressure remains elevated")

    if glucose > 140:
        concerns.append("glucose remains elevated")

    if concerns:
        messages.append("Key risk drivers: " + ", ".join(concerns) + ".")
    else:
        messages.append("No additional numeric risk drivers detected.")

    return "\n".join(messages)

