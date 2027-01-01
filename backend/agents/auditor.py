from __future__ import annotations

from collections.abc import Iterable as IterableABC
from typing import Any, Iterable


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _clean_items(values: Iterable[Any]) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()

    for value in values or []:
        item = str(value).strip()
        normalized = item.lower()
        if not item or normalized in seen:
            continue
        seen.add(normalized)
        items.append(item)

    return items


def _normalize_outputs(outputs) -> list[str]:
    if outputs is None:
        return []

    if isinstance(outputs, (str, bytes)):
        item = str(outputs).strip()
        return [item] if item else []

    if isinstance(outputs, dict):
        items = []
        for key, value in outputs.items():
            text = f"{key}: {value}".strip()
            if text:
                items.append(text)
        return items

    if isinstance(outputs, IterableABC):
        return _clean_items(outputs)

    item = str(outputs).strip()
    return [item] if item else []


def auditor_agent(outputs, risk_level=None, entities=None):
    entities = entities or {}

    messages = [
        "Audit Review:"
    ]

    if risk_level == "High":
        messages.append("Recommendations are appropriately escalated for high risk.")
    elif risk_level == "Moderate":
        messages.append("Recommendations are consistent with moderate risk.")
    else:
        messages.append("No major audit concerns identified.")

    cholesterol = _coerce_float(
        entities.get("cholesterol", entities.get("chol", 0))
    )
    blood_pressure = _coerce_float(
        entities.get("blood_pressure", entities.get("trestbps", entities.get("bp", 0)))
    )
    glucose = _coerce_float(
        entities.get("glucose", entities.get("blood_sugar", 0))
    )

    numeric_flags = []
    if cholesterol > 240:
        numeric_flags.append("cholesterol")
    if blood_pressure > 140:
        numeric_flags.append("blood pressure")
    if glucose > 140:
        numeric_flags.append("glucose")

    if numeric_flags:
        messages.append(
            "Active risk factors reviewed: " + ", ".join(numeric_flags) + "."
        )

    reviewed_outputs = _normalize_outputs(outputs)
    if reviewed_outputs:
        messages.append("Reviewed board outputs:")
        messages.extend(f"- {item}" for item in reviewed_outputs)

    if len(messages) == 1:
        messages.append("No additional audit concerns.")

    return "\n".join(messages)
