from __future__ import annotations

from typing import Any, Iterable

from backend.rag import search_medical_knowledge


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


def evidence_agent(diseases):
    evidence: list[str] = []
    seen: set[str] = set()

    for disease in _clean_items(diseases):
        docs = search_medical_knowledge(disease)

        for doc in docs or []:
            snippet = str(doc).strip()
            normalized = snippet.lower()
            if not snippet or normalized in seen:
                continue
            seen.add(normalized)
            evidence.append(snippet)

    return evidence

