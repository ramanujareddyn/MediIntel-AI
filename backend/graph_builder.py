"""Neo4j graph builder with safe local fallback."""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover - optional dependency
    GraphDatabase = None


NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "password")

_driver = None
_driver_checked = False
_driver_available = False
_lock = threading.Lock()

_fallback_graph = {
    "disease_medications": defaultdict(set),
    "disease_symptoms": defaultdict(set),
    "patient_diseases": defaultdict(set),
    "patient_medications": defaultdict(set),
    "patient_symptoms": defaultdict(set),
}


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def _titleize(value: Any) -> str:
    text = str(value or "").strip()
    return text.title() if text else ""


def _unique_values(values: Sequence[Any] | None) -> list[str]:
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


def _lookup_medical_entity(
    term: Any,
    medical_nlp: Sequence[Mapping[str, Any]] | None,
    target_type: str,
) -> Dict[str, Any] | None:
    normalized_term = _normalize(term)
    if not normalized_term:
        return None

    for entity in medical_nlp or []:
        entity_type = _normalize(entity.get("type"))
        label = _normalize(entity.get("label"))
        if target_type and target_type not in {entity_type, label}:
            continue

        candidates = {
            _normalize(entity.get("text")),
            _normalize(entity.get("canonical_name")),
        }
        if normalized_term in candidates:
            return dict(entity)

    return None


def _prepare_term_payloads(
    terms: Sequence[Any] | None,
    medical_nlp: Sequence[Mapping[str, Any]] | None,
    target_type: str,
) -> list[Dict[str, Any]]:
    payloads: list[Dict[str, Any]] = []
    seen: set[str] = set()

    for term in terms or []:
        term_text = str(term or "").strip()
        if not term_text:
            continue

        normalized = _normalize(term_text)
        if normalized in seen:
            continue
        seen.add(normalized)

        entity = _lookup_medical_entity(term_text, medical_nlp, target_type)
        canonical_name = str(
            entity.get("canonical_name") if entity else ""
        ).strip()
        if not canonical_name:
            canonical_name = _titleize(term_text)

        aliases = _unique_values([term_text, canonical_name])
        normalized_aliases = sorted(
            {
                _normalize(alias)
                for alias in aliases
                if _normalize(alias)
            }
        )

        payloads.append(
            {
                "name": canonical_name or term_text,
                "normalized_name": _normalize(canonical_name or term_text),
                "umls_id": (entity or {}).get("umls_id"),
                "source": (entity or {}).get("source", "legacy"),
                "confidence": float((entity or {}).get("confidence", 0) or 0),
                "label": (entity or {}).get("label", target_type.upper()),
                "type": (entity or {}).get("type", target_type.title()),
                "text": term_text,
                "aliases": aliases,
                "normalized_aliases": normalized_aliases,
            }
        )

    return payloads


def _get_driver():
    global _driver, _driver_checked, _driver_available
    if _driver_checked:
        return _driver if _driver_available else None

    if _driver is not None and _driver_available:
        return _driver

    if GraphDatabase is None:
        _driver_checked = True
        _driver_available = False
        return None

    try:
        _driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD),
            connection_timeout=2,
        )
        _driver.verify_connectivity()
        _driver_available = True
        _driver_checked = True
    except Exception:
        try:
            if _driver is not None:
                _driver.close()
        except Exception:
            pass
        _driver = None
        _driver_available = False
        _driver_checked = True

    return _driver


def get_graph_driver():
    return _get_driver()


def normalize_term(value: Any) -> str:
    return _normalize(value)


def _execute_write(session, func, *args):
    if hasattr(session, "execute_write"):
        return session.execute_write(func, *args)
    if hasattr(session, "write_transaction"):
        return session.write_transaction(func, *args)
    return func(session, *args)


def _create_disease(tx, disease: Mapping[str, Any]):
    tx.run(
        """
        MERGE (d:Disease {normalized_name: $normalized_name})
        SET d.name = $name,
            d.label = $label,
            d.type = $type,
            d.source = $source,
            d.umls_id = coalesce($umls_id, d.umls_id),
            d.aliases = coalesce(d.aliases, $aliases)
        """,
        **dict(disease),
    )


def _create_medication(tx, medication: Mapping[str, Any]):
    tx.run(
        """
        MERGE (m:Medication {normalized_name: $normalized_name})
        SET m.name = $name,
            m.label = $label,
            m.type = $type,
            m.source = $source,
            m.umls_id = coalesce($umls_id, m.umls_id),
            m.aliases = coalesce(m.aliases, $aliases)
        """,
        **dict(medication),
    )


def _create_symptom(tx, symptom: Mapping[str, Any]):
    tx.run(
        """
        MERGE (s:Symptom {normalized_name: $normalized_name})
        SET s.name = $name,
            s.label = $label,
            s.type = $type,
            s.source = $source,
            s.umls_id = coalesce($umls_id, s.umls_id),
            s.aliases = coalesce(s.aliases, $aliases)
        """,
        **dict(symptom),
    )


def _create_relation(tx, disease: str, medication: str):
    tx.run(
        """
        MATCH (d:Disease {normalized_name: $disease_normalized})
        MATCH (m:Medication {normalized_name: $medication_normalized})
        MERGE (d)-[:TREATED_BY]->(m)
        """,
        disease_normalized=_normalize(disease),
        medication_normalized=_normalize(medication),
    )


def _create_symptom_relation(tx, symptom: str, disease: str):
    tx.run(
        """
        MATCH (s:Symptom {normalized_name: $symptom_normalized})
        MATCH (d:Disease {normalized_name: $disease_normalized})
        MERGE (s)-[:INDICATES]->(d)
        """,
        symptom_normalized=_normalize(symptom),
        disease_normalized=_normalize(disease),
    )


def _create_patient(tx, patient_id: str):
    tx.run(
        """
        MERGE (p:Patient {patient_id: $patient_id})
        SET p.updated_at = datetime()
        """,
        patient_id=patient_id,
    )


def _create_patient_disease(tx, patient_id: str, disease: str):
    tx.run(
        """
        MATCH (p:Patient {patient_id: $patient_id})
        MATCH (d:Disease {normalized_name: $disease_normalized})
        MERGE (p)-[:HAS_DISEASE]->(d)
        """,
        patient_id=patient_id,
        disease_normalized=_normalize(disease),
    )


def _create_patient_medication(tx, patient_id: str, medication: str):
    tx.run(
        """
        MATCH (p:Patient {patient_id: $patient_id})
        MATCH (m:Medication {normalized_name: $medication_normalized})
        MERGE (p)-[:TAKES_MEDICATION]->(m)
        """,
        patient_id=patient_id,
        medication_normalized=_normalize(medication),
    )


def _create_patient_symptom(tx, patient_id: str, symptom: str):
    tx.run(
        """
        MATCH (p:Patient {patient_id: $patient_id})
        MATCH (s:Symptom {normalized_name: $symptom_normalized})
        MERGE (p)-[:HAS_SYMPTOM]->(s)
        """,
        patient_id=patient_id,
        symptom_normalized=_normalize(symptom),
    )


def _update_fallback_graph(
    diseases: Sequence[Mapping[str, Any]],
    medications: Sequence[Mapping[str, Any]],
    symptoms: Sequence[Mapping[str, Any]],
    patient_id: str | None = None,
) -> None:
    with _lock:
        for disease in diseases:
            disease_keys = {disease["normalized_name"]}
            disease_keys.update(disease.get("normalized_aliases", []))
            for medication in medications:
                for disease_key in disease_keys:
                    _fallback_graph["disease_medications"][disease_key].add(
                        medication["name"]
                    )
            for symptom in symptoms:
                for disease_key in disease_keys:
                    _fallback_graph["disease_symptoms"][disease_key].add(
                        symptom["name"]
                    )

        if patient_id:
            patient_key = _normalize(patient_id)
            for disease in diseases:
                _fallback_graph["patient_diseases"][patient_key].add(
                    disease["name"]
                )
            for medication in medications:
                _fallback_graph["patient_medications"][patient_key].add(
                    medication["name"]
                )
            for symptom in symptoms:
                _fallback_graph["patient_symptoms"][patient_key].add(
                    symptom["name"]
                )


def save_graph(
    diseases,
    medications,
    symptoms=None,
    patient_id: str | None = None,
    medical_nlp: Sequence[Mapping[str, Any]] | None = None,
):
    disease_payloads = _prepare_term_payloads(diseases, medical_nlp, "disease")
    medication_payloads = _prepare_term_payloads(
        medications,
        medical_nlp,
        "medication",
    )
    symptom_payloads = _prepare_term_payloads(symptoms, medical_nlp, "symptom")

    _update_fallback_graph(
        disease_payloads,
        medication_payloads,
        symptom_payloads,
        patient_id=patient_id,
    )

    driver = _get_driver()
    if driver is None:
        return {
            "storage": "fallback",
            "diseases": len(disease_payloads),
            "medications": len(medication_payloads),
            "symptoms": len(symptom_payloads),
            "relationships": len(disease_payloads) * len(medication_payloads),
        }

    try:
        with driver.session() as session:
            if patient_id:
                _execute_write(session, _create_patient, patient_id)

            for disease in disease_payloads:
                _execute_write(session, _create_disease, disease)
                if patient_id:
                    _execute_write(session, _create_patient_disease, patient_id, disease["name"])

            for medication in medication_payloads:
                _execute_write(session, _create_medication, medication)
                if patient_id:
                    _execute_write(session, _create_patient_medication, patient_id, medication["name"])

            for symptom in symptom_payloads:
                _execute_write(session, _create_symptom, symptom)
                if patient_id:
                    _execute_write(session, _create_patient_symptom, patient_id, symptom["name"])

            for disease in disease_payloads:
                for medication in medication_payloads:
                    _execute_write(session, _create_relation, disease["name"], medication["name"])

            for symptom in symptom_payloads:
                for disease in disease_payloads:
                    _execute_write(session, _create_symptom_relation, symptom["name"], disease["name"])

    except Exception:
        return {
            "storage": "fallback",
            "diseases": len(disease_payloads),
            "medications": len(medication_payloads),
            "symptoms": len(symptom_payloads),
            "relationships": len(disease_payloads) * len(medication_payloads),
        }

    return {
        "storage": "neo4j",
        "diseases": len(disease_payloads),
        "medications": len(medication_payloads),
        "symptoms": len(symptom_payloads),
        "relationships": len(disease_payloads) * len(medication_payloads),
    }


def _query_graph(query: str, params: Dict[str, Any]) -> list[str]:
    driver = _get_driver()
    if driver is None:
        return []

    try:
        with driver.session() as session:
            result = session.run(query, **params)
            values = []
            for row in result:
                value = row.get("name")
                if value not in (None, ""):
                    values.append(str(value))
            return values
    except Exception:
        return []


def get_medications(disease):
    normalized = _normalize(disease)
    if not normalized:
        return []

    query = """
    MATCH (d:Disease)-[:TREATED_BY]->(m:Medication)
    WHERE d.normalized_name = $disease_normalized
       OR toLower(d.name) = $disease_normalized
       OR $disease_normalized IN [alias IN coalesce(d.aliases, []) | toLower(alias)]
    RETURN DISTINCT m.name AS name
    ORDER BY name
    """

    meds = _query_graph(query, {"disease_normalized": normalized})
    if meds:
        return meds

    with _lock:
        return sorted(_fallback_graph["disease_medications"].get(normalized, set()))


def get_related_symptoms(disease):
    normalized = _normalize(disease)
    if not normalized:
        return []

    query = """
    MATCH (s:Symptom)-[:INDICATES]->(d:Disease)
    WHERE d.normalized_name = $disease_normalized
       OR toLower(d.name) = $disease_normalized
       OR $disease_normalized IN [alias IN coalesce(d.aliases, []) | toLower(alias)]
    RETURN DISTINCT s.name AS name
    ORDER BY name
    """

    symptoms = _query_graph(query, {"disease_normalized": normalized})
    if symptoms:
        return symptoms

    with _lock:
        return sorted(_fallback_graph["disease_symptoms"].get(normalized, set()))


def get_patient_graph(patient_id: str) -> Dict[str, list[str]]:
    normalized = _normalize(patient_id)
    if not normalized:
        return {"diseases": [], "medications": [], "symptoms": []}

    with _lock:
        return {
            "diseases": sorted(_fallback_graph["patient_diseases"].get(normalized, set())),
            "medications": sorted(
                _fallback_graph["patient_medications"].get(normalized, set())
            ),
            "symptoms": sorted(_fallback_graph["patient_symptoms"].get(normalized, set())),
        }
