"""Graph-RAG helpers for Neo4j-backed clinical relationships."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

from backend.graph_builder import get_medications, get_related_symptoms


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def _canonicalize_term(term: Any, medical_nlp: Sequence[Mapping[str, Any]] | None, target_type: str) -> str:
    normalized_term = _normalize(term)
    if not normalized_term:
        return ""

    for entity in medical_nlp or []:
        entity_type = _normalize(entity.get("type"))
        label = _normalize(entity.get("label"))
        if target_type not in {entity_type, label}:
            continue

        candidates = {
            _normalize(entity.get("text")),
            _normalize(entity.get("canonical_name")),
        }
        if normalized_term in candidates:
            return str(entity.get("canonical_name") or entity.get("text") or "").strip()

    return str(term or "").strip()


def graph_search(disease, medical_nlp: Sequence[Mapping[str, Any]] | None = None):
    disease_name = _canonicalize_term(disease, medical_nlp, "disease")
    if not disease_name:
        return {
            "disease": "",
            "medications": [],
            "symptoms": [],
            "summary": "No disease name provided.",
        }

    meds = get_medications(disease_name)
    symptoms = get_related_symptoms(disease_name)

    summary_parts = []
    if meds:
        summary_parts.append(
            "medications found: " + ", ".join(meds)
        )
    if symptoms:
        summary_parts.append(
            "symptoms linked: " + ", ".join(symptoms)
        )
    if not summary_parts:
        summary_parts.append("no graph links found")

    return {
        "disease": disease_name,
        "medications": meds,
        "symptoms": symptoms,
        "summary": f"For {disease_name}, " + "; ".join(summary_parts),
    }


def build_graph_rag(
    diseases: Sequence[Any] | None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
) -> list[Dict[str, Any]]:
    results: list[Dict[str, Any]] = []
    seen: set[str] = set()

    for disease in diseases or []:
        disease_name = str(disease or "").strip()
        if not disease_name:
            continue

        normalized = _normalize(disease_name)
        if normalized in seen:
            continue
        seen.add(normalized)

        results.append(graph_search(disease_name, medical_nlp=medical_nlp))

    return results


def graph_recommendation_strings(graph_rag: Sequence[Mapping[str, Any]] | None) -> list[str]:
    recommendations: list[str] = []

    for row in graph_rag or []:
        disease = str(row.get("disease", "")).strip()
        if not disease:
            continue

        medications = [str(item).strip() for item in row.get("medications", []) or [] if str(item).strip()]
        symptoms = [str(item).strip() for item in row.get("symptoms", []) or [] if str(item).strip()]

        pieces: list[str] = []
        if medications:
            pieces.append("medications found: " + ", ".join(medications))
        if symptoms:
            pieces.append("symptoms linked: " + ", ".join(symptoms))

        if pieces:
            recommendations.append(f"For {disease}, " + "; ".join(pieces))
        else:
            recommendations.append(f"For {disease}, no graph links found.")

    return recommendations
