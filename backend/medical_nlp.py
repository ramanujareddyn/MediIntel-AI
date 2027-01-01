"""Medical NLP and entity linking helpers.

SciSpacy is used when available. If it is not installed, the module
falls back to a deterministic rule-based extractor so the application
still returns structured medical entities and linked concepts.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence

from backend.extractor import DISEASES, MEDICATIONS, SYMPTOMS

try:
    import spacy
    from spacy.util import filter_spans
except Exception:
    spacy = None
    filter_spans = None


MEDICAL_CONCEPTS: Dict[str, Dict[str, Any]] = {
    "diabetes": {
        "canonical_name": "Diabetes Mellitus",
        "label": "DISEASE",
        "type": "Disease",
        "umls_id": "C0011849",
        "confidence": 0.97,
    },
    "hypertension": {
        "canonical_name": "Hypertension",
        "label": "DISEASE",
        "type": "Disease",
        "umls_id": "C0020538",
        "confidence": 0.97,
    },
    "heart disease": {
        "canonical_name": "Heart Disease",
        "label": "DISEASE",
        "type": "Disease",
        "umls_id": "C0018799",
        "confidence": 0.96,
    },
    "anemia": {
        "canonical_name": "Anemia",
        "label": "DISEASE",
        "type": "Disease",
        "umls_id": "C0002871",
        "confidence": 0.96,
    },
    "chest pain": {
        "canonical_name": "Chest Pain",
        "label": "SYMPTOM",
        "type": "Symptom",
        "umls_id": "C0008031",
        "confidence": 0.96,
    },
    "fatigue": {
        "canonical_name": "Fatigue",
        "label": "SYMPTOM",
        "type": "Symptom",
        "umls_id": "C0015672",
        "confidence": 0.96,
    },
    "shortness of breath": {
        "canonical_name": "Shortness of Breath",
        "label": "SYMPTOM",
        "type": "Symptom",
        "umls_id": "C0013404",
        "confidence": 0.96,
    },
    "dizziness": {
        "canonical_name": "Dizziness",
        "label": "SYMPTOM",
        "type": "Symptom",
        "umls_id": "C0012833",
        "confidence": 0.96,
    },
    "aspirin": {
        "canonical_name": "Aspirin",
        "label": "MEDICATION",
        "type": "Medication",
        "umls_id": "C0004057",
        "confidence": 0.96,
    },
    "metformin": {
        "canonical_name": "Metformin",
        "label": "MEDICATION",
        "type": "Medication",
        "umls_id": None,
        "confidence": 0.95,
    },
    "atorvastatin": {
        "canonical_name": "Atorvastatin",
        "label": "MEDICATION",
        "type": "Medication",
        "umls_id": None,
        "confidence": 0.95,
    },
}

LAB_RULES: Dict[str, Dict[str, Any]] = {
    "cholesterol": {
        "canonical_name": "Cholesterol",
        "label": "LAB_VALUE",
        "type": "Lab",
        "umls_id": None,
        "confidence": 0.99,
        "pattern": re.compile(
            r"\bcholesterol\b(?:\s*[:=]\s*|\s+is\s+|\s+of\s+)?(?P<value>\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    },
    "glucose": {
        "canonical_name": "Glucose",
        "label": "LAB_VALUE",
        "type": "Lab",
        "umls_id": None,
        "confidence": 0.99,
        "pattern": re.compile(
            r"\bglucose\b(?:\s*[:=]\s*|\s+is\s+|\s+of\s+)?(?P<value>\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    },
    "hemoglobin": {
        "canonical_name": "Hemoglobin",
        "label": "LAB_VALUE",
        "type": "Lab",
        "umls_id": None,
        "confidence": 0.99,
        "pattern": re.compile(
            r"\bhemoglobin\b(?:\s*[:=]\s*|\s+is\s+|\s+of\s+)?(?P<value>\d+(?:\.\d+)?)",
            re.IGNORECASE,
        ),
    },
    "blood pressure": {
        "canonical_name": "Blood Pressure",
        "label": "VITAL",
        "type": "Lab",
        "umls_id": None,
        "confidence": 0.98,
        "pattern": re.compile(
            r"\bblood pressure\b(?:\s*[:=]\s*|\s+is\s+)?(?P<value>\d{2,3}(?:/\d{2,3})?)",
            re.IGNORECASE,
        ),
    },
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _concept_for_text(text: str) -> Dict[str, Any] | None:
    return MEDICAL_CONCEPTS.get(_normalize(text))


def _iter_lexicon_terms() -> Sequence[str]:
    return sorted(MEDICAL_CONCEPTS.keys(), key=len, reverse=True)


def _span_overlaps(candidate: tuple[int, int], spans: Sequence[tuple[int, int]]) -> bool:
    c_start, c_end = candidate
    for start, end in spans:
        if c_start < end and c_end > start:
            return True
    return False


def _build_entity(
    text: str,
    *,
    start: int,
    end: int,
    source: str,
    label: str,
    canonical_name: str,
    entity_type: str,
    umls_id: str | None,
    confidence: float,
    value: str | None = None,
) -> Dict[str, Any]:
    entity = {
        "text": text,
        "normalized_text": _normalize(text),
        "canonical_name": canonical_name,
        "label": label,
        "type": entity_type,
        "umls_id": umls_id,
        "confidence": round(float(confidence), 3),
        "source": source,
        "start": start,
        "end": end,
    }
    if value is not None:
        entity["value"] = value
    return entity


def _build_spacy_pipeline():
    if spacy is None:
        return None, "rule-based"

    try:
        nlp = spacy.load("en_core_sci_sm")
        source = "scispacy"
    except Exception:
        nlp = spacy.blank("en")
        source = "rule-based"

    if "entity_ruler" in nlp.pipe_names:
        ruler = nlp.get_pipe("entity_ruler")
    else:
        ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER"})

    patterns = []
    for term, meta in MEDICAL_CONCEPTS.items():
        patterns.append({"label": meta["label"], "pattern": term})
    ruler.add_patterns(patterns)

    return nlp, source


_NLP, _PIPELINE_SOURCE = _build_spacy_pipeline()


def _extract_with_spacy(text: str) -> list[Dict[str, Any]]:
    if _NLP is None:
        return []

    try:
        doc = _NLP(text)
    except Exception:
        return []

    entities: list[Dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for ent in doc.ents:
        normalized = _normalize(ent.text)
        concept = MEDICAL_CONCEPTS.get(normalized)

        if concept is not None:
            entity = _build_entity(
                ent.text,
                start=ent.start_char,
                end=ent.end_char,
                source="scispacy" if _PIPELINE_SOURCE == "scispacy" else "rule-based",
                label=concept["label"],
                canonical_name=concept["canonical_name"],
                entity_type=concept["type"],
                umls_id=concept["umls_id"],
                confidence=concept["confidence"],
            )
        else:
            label = ent.label_.upper() if ent.label_ else "ENTITY"
            inferred_type = {
                "CHEMICAL": "Medication",
                "DRUG": "Medication",
                "DISEASE": "Disease",
                "DISORDER": "Disease",
                "SYMPTOM": "Symptom",
            }.get(label, label.title())
            entity = _build_entity(
                ent.text,
                start=ent.start_char,
                end=ent.end_char,
                source="scispacy",
                label=label,
                canonical_name=ent.text.strip().title(),
                entity_type=inferred_type,
                umls_id=None,
                confidence=0.82,
            )

        spans.append((ent.start_char, ent.end_char))
        entities.append(entity)

    if filter_spans is not None:
        # Ensure nested spans from the model/ruler don't duplicate.
        unique_spans = filter_spans(
            [
                (entity["start"], entity["end"])
                for entity in entities
            ]
        )
        unique_entities = []
        seen = set()
        for entity in entities:
            span = (entity["start"], entity["end"])
            if span in seen:
                continue
            if span in {(s.start, s.end) for s in unique_spans}:
                unique_entities.append(entity)
                seen.add(span)
        return unique_entities

    return entities


def _extract_with_rules(text: str) -> list[Dict[str, Any]]:
    lower_text = text.lower()
    entities: list[Dict[str, Any]] = []
    spans: list[tuple[int, int]] = []

    for term in _iter_lexicon_terms():
        meta = MEDICAL_CONCEPTS[term]
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for match in pattern.finditer(text):
            candidate = (match.start(), match.end())
            if _span_overlaps(candidate, spans):
                continue
            spans.append(candidate)
            entities.append(
                _build_entity(
                    match.group(0),
                    start=match.start(),
                    end=match.end(),
                    source="rule-based",
                    label=meta["label"],
                    canonical_name=meta["canonical_name"],
                    entity_type=meta["type"],
                    umls_id=meta["umls_id"],
                    confidence=meta["confidence"],
                )
            )

    for term, meta in LAB_RULES.items():
        pattern = meta["pattern"]
        for match in pattern.finditer(text):
            candidate = (match.start(), match.end())
            if _span_overlaps(candidate, spans):
                continue
            spans.append(candidate)
            value = match.group("value")
            entities.append(
                _build_entity(
                    match.group(0),
                    start=match.start(),
                    end=match.end(),
                    source="lab-regex",
                    label=meta["label"],
                    canonical_name=meta["canonical_name"],
                    entity_type=meta["type"],
                    umls_id=meta["umls_id"],
                    confidence=meta["confidence"],
                    value=value,
                )
            )

    if entities:
        return entities

    # Fallback to the legacy vocabulary to keep the output useful even when
    # only the older extractor terms are present.
    legacy_terms = {
        **{term: {"label": "DISEASE", "type": "Disease", "canonical_name": term.title(), "confidence": 0.9} for term in DISEASES},
        **{term: {"label": "SYMPTOM", "type": "Symptom", "canonical_name": term.title(), "confidence": 0.9} for term in SYMPTOMS},
        **{term: {"label": "MEDICATION", "type": "Medication", "canonical_name": term.title(), "confidence": 0.9} for term in MEDICATIONS},
    }
    for term, meta in legacy_terms.items():
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for match in pattern.finditer(lower_text):
            candidate = (match.start(), match.end())
            if _span_overlaps(candidate, spans):
                continue
            spans.append(candidate)
            entities.append(
                _build_entity(
                    match.group(0),
                    start=match.start(),
                    end=match.end(),
                    source="legacy-rule",
                    label=meta["label"],
                    canonical_name=meta["canonical_name"],
                    entity_type=meta["type"],
                    umls_id=None,
                    confidence=meta["confidence"],
                )
            )

    return entities


def extract_medical_entities(text: str) -> list[Dict[str, Any]]:
    """Return structured medical entities with linking metadata."""

    text = text or ""
    if not text.strip():
        return []

    entities = _extract_with_spacy(text)
    if not entities:
        entities = _extract_with_rules(text)

    entities.sort(key=lambda item: (item.get("start", 0), item.get("end", 0), item.get("canonical_name", "")))
    return entities


def summarize_medical_entities(entities: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Return basic counts for dashboard metrics."""

    counts = Counter((entity.get("type") or "Unknown") for entity in entities)
    labels = Counter((entity.get("label") or "Unknown") for entity in entities)
    linked = sum(1 for entity in entities if entity.get("umls_id"))

    return {
        "total": len(list(entities)),
        "counts_by_type": dict(counts),
        "counts_by_label": dict(labels),
        "linked_entities": linked,
    }
