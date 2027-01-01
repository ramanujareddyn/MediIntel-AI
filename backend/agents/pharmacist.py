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


def pharmacist_agent(entities):
    medications = _clean_items(entities.get("medications", []))

    if medications:
        return "Current medications: " + ", ".join(medications)

    return "No medications detected."
