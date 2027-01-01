"""Clinical chat assistant for patient-aware medical Q&A."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping, Sequence

from backend.groq_client import model as groq_model
from backend.rag import search_medical_knowledge


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return [item for item in value if item not in (None, "")]
    if isinstance(value, tuple) or isinstance(value, set):
        return [item for item in value if item not in (None, "")]
    return [value]


def _to_number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


def _normalized_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def _matches_term(question: str, term: str, aliases: Sequence[str] = ()) -> bool:
    normalized_question = _normalized_text(question)
    if not normalized_question:
        return False

    candidates = [term, *aliases]
    if any(candidate in normalized_question for candidate in candidates):
        return True

    tokens = re.findall(r"[a-z0-9]+", normalized_question)
    for candidate in candidates:
        for token in tokens:
            if SequenceMatcher(None, token, candidate).ratio() >= 0.82:
                return True

    return False


def _format_lines(title: str, lines: Sequence[str]) -> str:
    body = "\n".join(lines) if lines else "None"
    return f"{title}:\n{body}"


def _entity_summary_lines(entities: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []

    cholesterol = entities.get("cholesterol")
    glucose = entities.get("glucose")
    hemoglobin = entities.get("hemoglobin")
    blood_pressure = entities.get("blood_pressure")

    if cholesterol not in (None, ""):
        numeric = _to_number(cholesterol)
        if numeric is not None:
            status = "elevated" if numeric > 200 else "within the usual range"
            lines.append(f"Cholesterol: {cholesterol} ({status})")
        else:
            lines.append(f"Cholesterol: {cholesterol}")

    if glucose not in (None, ""):
        numeric = _to_number(glucose)
        if numeric is not None:
            status = "elevated" if numeric > 140 else "within the usual range"
            lines.append(f"Glucose: {glucose} ({status})")
        else:
            lines.append(f"Glucose: {glucose}")

    if hemoglobin not in (None, ""):
        lines.append(f"Hemoglobin: {hemoglobin}")

    if blood_pressure not in (None, ""):
        lines.append(f"Blood pressure: {blood_pressure}")

    diseases = _as_list(entities.get("diseases"))
    symptoms = _as_list(entities.get("symptoms"))
    medications = _as_list(entities.get("medications"))

    if diseases:
        lines.append("Diseases: " + ", ".join(map(str, diseases)))
    if symptoms:
        lines.append("Symptoms: " + ", ".join(map(str, symptoms)))
    if medications:
        lines.append("Medications: " + ", ".join(map(str, medications)))

    return lines


def _graph_relationship_lines(entities: Mapping[str, Any]) -> list[str]:
    diseases = [str(item) for item in _as_list(entities.get("diseases"))]
    symptoms = [str(item) for item in _as_list(entities.get("symptoms"))]
    medications = [str(item) for item in _as_list(entities.get("medications"))]

    lines: list[str] = []
    for disease in diseases:
        for symptom in symptoms:
            lines.append(f"{symptom} indicates {disease}")
        for medication in medications:
            lines.append(f"{medication} treats {disease}")

    if not lines:
        lines.append("No graph relationships were extracted from the report.")

    return lines


def _graph_rag_lines(graph_rag: Sequence[Mapping[str, Any]] | None) -> list[str]:
    lines: list[str] = []
    if not graph_rag:
        return lines

    for item in list(graph_rag)[:15]:
        disease = str(item.get("disease", "")).strip()
        if not disease:
            continue

        meds = [str(med).strip() for med in item.get("medications", []) or [] if str(med).strip()]
        symptoms = [str(symptom).strip() for symptom in item.get("symptoms", []) or [] if str(symptom).strip()]

        parts: list[str] = []
        if meds:
            parts.append("medications: " + ", ".join(meds))
        if symptoms:
            parts.append("symptoms: " + ", ".join(symptoms))

        if parts:
            lines.append(f"{disease} -> " + "; ".join(parts))
        else:
            lines.append(f"{disease} -> no graph matches")

    return lines


def _medical_nlp_lines(medical_nlp: Sequence[Mapping[str, Any]] | None) -> list[str]:
    lines: list[str] = []
    if not medical_nlp:
        return lines

    for entity in list(medical_nlp)[:15]:
        canonical = str(
            entity.get("canonical_name")
            or entity.get("text")
            or ""
        ).strip()
        if not canonical:
            continue

        details: list[str] = []
        entity_type = str(entity.get("type", "")).strip()
        label = str(entity.get("label", "")).strip()
        umls_id = str(entity.get("umls_id", "")).strip()
        source = str(entity.get("source", "")).strip()
        confidence = entity.get("confidence")
        value = entity.get("value")

        if entity_type:
            details.append(entity_type)
        if label and label != entity_type:
            details.append(label)
        if umls_id:
            details.append(f"UMLS {umls_id}")
        if confidence not in (None, ""):
            try:
                details.append(f"confidence {float(confidence):.2f}")
            except Exception:
                details.append(f"confidence {confidence}")
        if value not in (None, ""):
            details.append(f"value {value}")
        if source:
            details.append(f"source {source}")

        if details:
            lines.append(f"{canonical} ({'; '.join(details)})")
        else:
            lines.append(canonical)

    return lines


def _find_medical_nlp_entity(
    medical_nlp: Sequence[Mapping[str, Any]] | None,
    terms: Sequence[str],
) -> Mapping[str, Any] | None:
    normalized_terms = {
        _normalized_text(term)
        for term in terms
        if term
    }
    if not normalized_terms or not medical_nlp:
        return None

    for entity in medical_nlp:
        candidates = {
            _normalized_text(entity.get("canonical_name")),
            _normalized_text(entity.get("text")),
        }
        if normalized_terms.intersection(candidates):
            return entity

    return None


def _history_lines(conversation_history: Sequence[Mapping[str, Any]] | None) -> list[str]:
    lines: list[str] = []
    if not conversation_history:
        return lines

    for message in list(conversation_history)[-6:]:
        role = str(message.get("role", "user")).strip().title()
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")

    return lines


def build_context(
    entities: Mapping[str, Any] | None,
    risk_level: str | None,
    recommendations: Sequence[str] | None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
    graph_rag: Sequence[Mapping[str, Any]] | None = None,
    clinical_summary: str | None = None,
    clinical_consensus: str | None = None,
    alerts: Sequence[Mapping[str, Any]] | None = None,
    clinical_warnings: Sequence[str] | None = None,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
    medical_knowledge: Sequence[str] | None = None,
) -> str:
    """Build a structured context block for the chat assistant."""

    normalized_entities = entities or {}
    recommendations_list = [str(item) for item in _as_list(recommendations)]
    alerts_list = list(alerts or [])
    warning_list = [str(item) for item in _as_list(clinical_warnings)]
    knowledge_list = [str(item) for item in _as_list(medical_knowledge)]

    sections = [
        _format_lines("Patient Data", _entity_summary_lines(normalized_entities)),
        _format_lines("Risk Level", [risk_level or "Unknown"]),
        _format_lines(
            "Recommendations",
            [f"- {item}" for item in recommendations_list] if recommendations_list else [],
        ),
        _format_lines(
            "Clinical Summary",
            [clinical_summary] if clinical_summary else [],
        ),
        _format_lines(
            "Clinical Consensus",
            [clinical_consensus] if clinical_consensus else [],
        ),
        _format_lines("Medical NLP", _medical_nlp_lines(medical_nlp)),
        _format_lines("Graph-RAG Evidence", _graph_rag_lines(graph_rag)),
        _format_lines(
            "Alerts",
            [
                f"- {str(item.get('severity', 'INFO')).upper()}: {item.get('message', '')}"
                for item in alerts_list
            ]
            if alerts_list
            else [],
        ),
        _format_lines(
            "Clinical Warnings",
            [f"- {item}" for item in warning_list] if warning_list else [],
        ),
        _format_lines("Graph-RAG", _graph_relationship_lines(normalized_entities)),
        _format_lines(
            "Medical Knowledge",
            [f"- {item}" for item in knowledge_list] if knowledge_list else [],
        ),
        _format_lines("Conversation History", _history_lines(conversation_history)),
    ]

    return "\n\n".join(section for section in sections if section.strip())


def _summarize_recommendations(recommendations: Sequence[str] | None) -> str:
    recs = [str(item).strip() for item in _as_list(recommendations) if str(item).strip()]
    if not recs:
        return "I do not have specific recommendations yet."
    if len(recs) == 1:
        return f"My main recommendation is: {recs[0]}"
    return "My main recommendations are: " + "; ".join(recs)


def _explain_risk(
    entities: Mapping[str, Any],
    risk_level: str | None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    cholesterol = _to_number(entities.get("cholesterol"))
    glucose = _to_number(entities.get("glucose"))

    if cholesterol is None:
        cholesterol_entity = _find_medical_nlp_entity(medical_nlp, ("cholesterol",))
        if cholesterol_entity is not None:
            cholesterol = _to_number(cholesterol_entity.get("value") or cholesterol_entity.get("text"))

    if glucose is None:
        glucose_entity = _find_medical_nlp_entity(medical_nlp, ("glucose",))
        if glucose_entity is not None:
            glucose = _to_number(glucose_entity.get("value") or glucose_entity.get("text"))

    reasons: list[str] = []

    if cholesterol is not None:
        if cholesterol > 200:
            reasons.append(
                f"cholesterol is {cholesterol:g}, which is above the usual 200 mg/dL threshold"
            )
    if glucose is not None:
        if glucose > 140:
            reasons.append(
                f"glucose is {glucose:g}, which is above the usual 140 mg/dL threshold"
            )

    if risk_level and risk_level.lower() == "moderate":
        if reasons:
            return (
                f"Your risk is moderate because {', and '.join(reasons)}. "
                "In this app, moderate risk appears when one major marker crosses the threshold."
            )
        return (
            "Your risk is moderate, but I do not have enough numeric lab values to explain "
            "the exact trigger. The report likely contains a marker that crossed the threshold."
        )

    if risk_level and risk_level.lower() == "high":
        if reasons:
            return (
                f"Your risk is high because {', and '.join(reasons)}. "
                "When multiple markers are elevated, cardiovascular risk increases further."
            )
        return "Your risk is high based on the available clinical inputs."

    if risk_level and risk_level.lower() == "low":
        return (
            "Your risk is low because the main markers used by this app were not elevated."
        )

    return "I can explain the risk level once I have the report values."


def _explain_metric(
    question: str,
    entities: Mapping[str, Any],
    name: str,
    alias: str,
    threshold: float | None = None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
) -> str | None:
    if not _matches_term(question, name, (alias,)):
        return None

    value = entities.get(name)
    if value in (None, ""):
        nlp_entity = _find_medical_nlp_entity(medical_nlp, (name, alias))
        if nlp_entity is not None:
            value = nlp_entity.get("value") or nlp_entity.get("text")
        if value in (None, ""):
            return f"I could not find a {alias} value in the uploaded report."

    numeric = _to_number(value)
    if numeric is not None and threshold is not None:
        status = "elevated" if numeric > threshold else "within the usual range"
        return (
            f"Your {alias} is {numeric:g}. That is {status}. "
            f"{alias.capitalize()} matters because abnormal values can change cardiovascular risk."
        )

    return f"Your {alias} value is {value}."


def _explain_medication(question: str) -> str | None:
    if _matches_term(question, "metformin"):
        return (
            "Metformin is commonly used to lower blood sugar and improve insulin sensitivity, "
            "especially in type 2 diabetes."
        )

    if _matches_term(question, "aspirin"):
        return (
            "Aspirin is used to reduce pain and inflammation and may be prescribed to help "
            "lower clotting risk in selected patients."
        )

    if _matches_term(question, "atorvastatin"):
        return (
            "Atorvastatin is used to lower LDL cholesterol and reduce cardiovascular risk."
        )

    return None


def _fallback_answer(
    question: str,
    entities: Mapping[str, Any],
    risk_level: str | None,
    recommendations: Sequence[str] | None,
    clinical_summary: str | None,
    clinical_consensus: str | None,
    medical_knowledge: Sequence[str] | None,
    clinical_warnings: Sequence[str] | None = None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
    graph_rag: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    normalized_question = _normalized_text(question)
    if not normalized_question:
        return "Please ask a clinical question about your report or a medical concept."

    metric_answer = _explain_metric(
        question,
        entities,
        "cholesterol",
        "cholesterol",
        200,
        medical_nlp,
    )
    if metric_answer:
        return metric_answer

    metric_answer = _explain_metric(
        question,
        entities,
        "glucose",
        "glucose",
        140,
        medical_nlp,
    )
    if metric_answer:
        return metric_answer

    metric_answer = _explain_metric(
        question,
        entities,
        "hemoglobin",
        "hemoglobin",
        medical_nlp=medical_nlp,
    )
    if metric_answer:
        return metric_answer

    if _matches_term(question, "blood pressure", ("bp",)):
        value = entities.get("blood_pressure")
        if value in (None, ""):
            nlp_entity = _find_medical_nlp_entity(medical_nlp, ("blood pressure", "bp"))
            if nlp_entity is not None:
                value = nlp_entity.get("value") or nlp_entity.get("text")
        if value in (None, ""):
            return "I could not find a blood pressure value in the uploaded report."
        return f"Your blood pressure is {value}."

    medication_answer = _explain_medication(question)
    if medication_answer:
        return medication_answer

    if any(
        phrase in normalized_question
        for phrase in (
            "interaction",
            "interactions",
            "contraindication",
            "contraindicated",
            "safe with",
            "medication safety",
            "drug safety",
            "kidney disease",
        )
    ):
        warnings = [str(item).strip() for item in _as_list(clinical_warnings) if str(item).strip()]
        if warnings:
            return (
                "Medication safety findings: "
                + " ".join(warnings[:2])
                + " Please review the medication plan with the clinical team."
            )

    if "risk" in normalized_question or "why" in normalized_question:
        return _explain_risk(entities, risk_level, medical_nlp)

    if any(
        phrase in normalized_question
        for phrase in (
            "recommend",
            "should i follow",
            "what should i do",
            "lifestyle change",
            "follow up",
        )
    ):
        return _summarize_recommendations(recommendations)

    if any(
        phrase in normalized_question
        for phrase in (
            "simple language",
            "plain language",
            "explain my report",
            "summarize",
            "summary",
        )
    ):
        summary_bits = []
        summary_bits.append(f"Your risk level is {risk_level or 'Unknown'}.")

        cholesterol = entities.get("cholesterol")
        if cholesterol not in (None, ""):
            summary_bits.append(f"Cholesterol: {cholesterol}.")

        glucose = entities.get("glucose")
        if glucose not in (None, ""):
            summary_bits.append(f"Glucose: {glucose}.")

        diseases = _as_list(entities.get("diseases"))
        if diseases:
            summary_bits.append("Conditions mentioned: " + ", ".join(map(str, diseases)) + ".")

        if medical_nlp:
            nlp_entities = []
            for item in _medical_nlp_lines(medical_nlp):
                nlp_entities.append(item.split(" (", 1)[0])
            if nlp_entities:
                summary_bits.append("Medical NLP detected: " + ", ".join(nlp_entities[:5]) + ".")

        if graph_rag:
            graph_lines = []
            for item in list(graph_rag)[:3]:
                summary = str(item.get("summary") or "").strip()
                if summary:
                    graph_lines.append(summary)
            if graph_lines:
                summary_bits.append("Graph-RAG evidence: " + " ".join(graph_lines))

        if recommendations:
            summary_bits.append(_summarize_recommendations(recommendations))

        warnings = [str(item).strip() for item in _as_list(clinical_warnings) if str(item).strip()]
        if warnings:
            summary_bits.append("Clinical warnings: " + "; ".join(warnings[:3]))

        if clinical_summary:
            summary_bits.append(clinical_summary)

        return " ".join(summary_bits)

    if clinical_consensus:
        return clinical_consensus

    if clinical_summary:
        return clinical_summary

    if medical_knowledge:
        knowledge = [str(item).strip() for item in _as_list(medical_knowledge) if str(item).strip()]
        if knowledge:
            return "Here is the most relevant medical guidance I found: " + " ".join(
                knowledge[:2]
            )

    return (
        "I can help explain your report, risk level, medications, lab values, and next steps. "
        "Please try asking about cholesterol, glucose, metformin, recommendations, or why the risk level changed."
    )


def clinical_chat(
    question: str,
    entities: Mapping[str, Any] | None = None,
    risk_level: str | None = None,
    recommendations: Sequence[str] | None = None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
    graph_rag: Sequence[Mapping[str, Any]] | None = None,
    clinical_summary: str | None = None,
    clinical_consensus: str | None = None,
    alerts: Sequence[Mapping[str, Any]] | None = None,
    clinical_warnings: Sequence[str] | None = None,
    conversation_history: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Answer a clinical question using patient context and medical knowledge."""

    question = (question or "").strip()
    entities = entities or {}
    medical_knowledge = search_medical_knowledge(question) if question else []
    context = build_context(
        entities=entities,
        risk_level=risk_level,
        recommendations=recommendations,
        medical_nlp=medical_nlp,
        graph_rag=graph_rag,
        clinical_summary=clinical_summary,
        clinical_consensus=clinical_consensus,
        alerts=alerts,
        clinical_warnings=clinical_warnings,
        conversation_history=conversation_history,
        medical_knowledge=medical_knowledge,
    )

    prompt = f"""
You are MediIntel-AI, an AI Clinical Assistant.

Use the following context to answer the user's question.

Rules:
- Answer clearly and directly.
- Use patient data, medical NLP, Graph-RAG, clinical history, and Groq context when available.
- If the report data explains the question, say exactly why.
- If the question is general medical knowledge, answer with the medical knowledge snippets.
- Do not invent values that are not present in the context.
- If information is missing, say what is missing.
- Keep the answer concise, clear, and patient-friendly.

Question:
{question or "No question provided"}

Context:
{context or "No additional context available."}
"""

    if groq_model is not None:
        try:
            response = groq_model.generate_content(prompt)
            text = getattr(response, "text", "") or str(response)
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

    return _fallback_answer(
        question=question,
        entities=entities,
        risk_level=risk_level,
        recommendations=recommendations,
        clinical_summary=clinical_summary,
        clinical_consensus=clinical_consensus,
        medical_knowledge=medical_knowledge,
        clinical_warnings=clinical_warnings,
        medical_nlp=medical_nlp,
        graph_rag=graph_rag,
    )
