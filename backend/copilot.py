from __future__ import annotations

from typing import Any, Mapping, Sequence

from backend.chatbot import build_context
from backend.rag import search_medical_knowledge


def _normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _collect_knowledge_terms(
    entities: Mapping[str, Any],
    medical_nlp: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()

    def add_term(value: Any) -> None:
        normalized = _normalize_text(value)
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        terms.append(str(value).strip())

    for disease in entities.get("diseases", []) or []:
        add_term(disease)
    for symptom in entities.get("symptoms", []) or []:
        add_term(symptom)
    for medication in entities.get("medications", []) or []:
        add_term(medication)

    for key in ("cholesterol", "glucose", "hemoglobin", "blood_pressure"):
        value = entities.get(key)
        if value not in (None, ""):
            add_term(f"{key} {value}")

    for item in medical_nlp or []:
        entity_type = str(item.get("type", "")).strip().lower()
        label = str(item.get("label", "")).strip().lower()
        if entity_type not in {"disease", "symptom", "medication", "lab"} and label not in {
            "disease",
            "symptom",
            "medication",
            "lab_value",
            "vital",
        }:
            continue

        canonical_name = item.get("canonical_name") or item.get("text")
        add_term(canonical_name)
        value = item.get("value")
        if value not in (None, ""):
            add_term(f"{canonical_name} {value}")

    return terms


def _medical_nlp_highlights(
    medical_nlp: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    highlights: list[str] = []
    seen: set[str] = set()

    for item in medical_nlp or []:
        canonical_name = str(item.get("canonical_name") or item.get("text") or "").strip()
        if not canonical_name:
            continue

        entity_type = str(item.get("type", "")).strip()
        value = item.get("value")
        if entity_type == "Disease":
            text = f"{canonical_name} (Disease)"
        elif entity_type == "Medication":
            text = f"{canonical_name} (Medication)"
        elif entity_type == "Symptom":
            text = f"{canonical_name} (Symptom)"
        elif value not in (None, ""):
            text = f"{canonical_name}: {value}"
        else:
            text = canonical_name

        normalized = _normalize_text(text)
        if normalized in seen:
            continue
        seen.add(normalized)
        highlights.append(text)

    return highlights


def _build_local_summary(
    entities,
    risk_level,
    recommendations,
    medical_context,
    medical_nlp=None,
    graph_rag=None,
    clinical_warnings=None,
):
    summary_lines = []
    summary_lines.append(f"Patient risk level: {risk_level}.")

    cholesterol = entities.get("cholesterol")
    if cholesterol not in (None, ""):
        summary_lines.append(f"Cholesterol: {cholesterol}.")

    glucose = entities.get("glucose")
    if glucose not in (None, ""):
        summary_lines.append(f"Glucose: {glucose}.")

    if medical_nlp:
        highlights = _medical_nlp_highlights(medical_nlp)
        if highlights:
            summary_lines.append(
                "Medical NLP findings: " + ", ".join(highlights[:6])
            )

    if graph_rag:
        graph_lines = []
        for item in list(graph_rag)[:3]:
            summary = str(item.get("summary") or "").strip()
            if summary:
                graph_lines.append(summary)
        if graph_lines:
            summary_lines.append("Graph-RAG evidence: " + " ".join(graph_lines))

    recommendations_text = ", ".join(recommendations) if recommendations else "None"
    summary_lines.append("Recommendations: " + recommendations_text)

    warning_text = [str(item).strip() for item in (clinical_warnings or []) if str(item).strip()]
    if warning_text:
        summary_lines.append("Clinical warnings: " + "; ".join(warning_text[:4]))

    if medical_context:
        summary_lines.append(
            "Clinical guidance: "
            + " ".join(str(item).strip() for item in medical_context[:2] if str(item).strip())
        )

    return " ".join(summary_lines)


def generate_clinical_response(
    entities,
    risk_level,
    recommendations,
    medical_nlp=None,
    graph_rag=None,
    clinical_warnings=None,
):
    knowledge_query_terms = _collect_knowledge_terms(entities, medical_nlp)
    knowledge_query = " ".join(knowledge_query_terms).strip() or str(entities)
    medical_context = search_medical_knowledge(knowledge_query)
    context = build_context(
        entities=entities,
        risk_level=risk_level,
        recommendations=recommendations,
        medical_nlp=medical_nlp,
        graph_rag=graph_rag,
        medical_knowledge=medical_context,
        clinical_warnings=clinical_warnings,
    )

    prompt = f"""
You are an AI Clinical Decision Support Assistant.

Write a concise, professional clinical summary that helps the patient
understand their result.

Use the context below:

{context}

Explain:

1. Why the patient received this risk level
2. Key concerns
3. Lifestyle improvements
4. Recommended follow-up actions

Keep the response clear and patient-friendly.
"""

    try:
        from backend.groq_client import model
    except Exception:
        model = None

    if model is None:
        return _build_local_summary(
            entities,
            risk_level,
            recommendations,
            medical_context,
            medical_nlp=medical_nlp,
            graph_rag=graph_rag,
            clinical_warnings=clinical_warnings,
        )

    try:
        response = model.generate_content(
            prompt
        )
        text = getattr(response, "text", "") or ""
        if text.strip():
            return text.strip()
    except Exception:
        pass

    return _build_local_summary(
        entities,
        risk_level,
        recommendations,
        medical_context,
        medical_nlp=medical_nlp,
        graph_rag=graph_rag,
        clinical_warnings=clinical_warnings,
    )
