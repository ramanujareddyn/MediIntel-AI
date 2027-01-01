"""Clinical reasoning engine for medication safety warnings."""

from __future__ import annotations

from typing import Any, Mapping

from backend.drug_interactions import detect_interactions


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def clinical_reasoning(entities: Mapping[str, Any] | None):
    warnings = detect_interactions(entities)
    if not warnings:
        return []

    outputs = list(warnings)
    guidance = "Medication review recommended."
    if _normalize(guidance) not in {_normalize(item) for item in outputs}:
        outputs.append(guidance)

    return outputs
