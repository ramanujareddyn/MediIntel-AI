from __future__ import annotations

from typing import Any, Iterable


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


def doctor_agent(entities):
    diseases = _clean_items(entities.get("diseases", []))
    symptoms = _clean_items(entities.get("symptoms", []))

    lines: list[str] = []

    if diseases:
        lines.append("Possible conditions: " + ", ".join(diseases))
    else:
        lines.append("No conditions detected.")

    if symptoms:
        lines.append("Associated symptoms: " + ", ".join(symptoms))

    return "\n".join(lines)

