"""Clinical drug interaction detection built on graph contraindications."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from backend.graph_reasoning import (
    get_contraindications,
    seed_default_contraindications,
)


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def _unique_items(values: Sequence[Any] | None) -> list[str]:
    seen: set[str] = set()
    results: list[str] = []
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        normalized = _normalize(text)
        if normalized in seen:
            continue
        seen.add(normalized)
        results.append(text)
    return results


def _same_concept(left: Any, right: Any) -> bool:
    left_norm = _normalize(left)
    right_norm = _normalize(right)
    if not left_norm or not right_norm:
        return False

    return (
        left_norm == right_norm
        or left_norm in right_norm
        or right_norm in left_norm
    )


def detect_interactions(entities: Mapping[str, Any] | None):
    seed_default_contraindications()

    payload = entities or {}
    diseases = _unique_items(payload.get("diseases"))
    medications = _unique_items(payload.get("medications"))

    warnings: list[str] = []
    seen: set[str] = set()

    for medication in medications:
        contraindications = get_contraindications(medication)
        if not contraindications:
            continue

        for disease in diseases:
            for contraindication in contraindications:
                if not _same_concept(disease, contraindication):
                    continue

                message = (
                    f"{medication} requires caution in patients with {disease}."
                )
                normalized_message = _normalize(message)
                if normalized_message in seen:
                    break
                seen.add(normalized_message)
                warnings.append(message)
                break

    return warnings
