"""Clinical graph reasoning helpers for medication contraindications."""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

from backend.graph_builder import get_graph_driver, normalize_term


DEFAULT_CONTRAINDICATIONS: dict[str, tuple[str, ...]] = {
    "Metformin": ("Kidney Disease",),
}

_fallback_contraindications: defaultdict[str, set[str]] = defaultdict(set)
_fallback_lock = threading.Lock()
_seed_lock = threading.Lock()
_defaults_seeded = False


def _titleize(value: Any) -> str:
    text = str(value or "").strip()
    return text.title() if text else ""


def _normalize(value: Any) -> str:
    return normalize_term(value)


def _execute_write(session, func, *args):
    if hasattr(session, "execute_write"):
        return session.execute_write(func, *args)
    if hasattr(session, "write_transaction"):
        return session.write_transaction(func, *args)
    return func(session, *args)


def _iter_pairs(
    pairs: Sequence[Any] | Mapping[str, Any] | None,
) -> Iterable[tuple[Any, Any]]:
    if not pairs:
        return []

    if isinstance(pairs, Mapping):
        normalized_pairs: list[tuple[Any, Any]] = []
        for medication, diseases in pairs.items():
            if isinstance(diseases, (list, tuple, set)):
                for disease in diseases:
                    normalized_pairs.append((medication, disease))
            else:
                normalized_pairs.append((medication, diseases))
        return normalized_pairs

    normalized_pairs = []
    for item in pairs:
        if isinstance(item, Mapping):
            medication = item.get("medication") or item.get("drug") or item.get("name")
            disease = item.get("disease") or item.get("condition")
            if medication and disease:
                normalized_pairs.append((medication, disease))
            continue

        if isinstance(item, (list, tuple)) and len(item) >= 2:
            normalized_pairs.append((item[0], item[1]))

    return normalized_pairs


def _register_fallback(medication: Any, disease: Any) -> None:
    medication_key = _normalize(medication)
    disease_name = _titleize(disease)
    if not medication_key or not disease_name:
        return

    with _fallback_lock:
        _fallback_contraindications[medication_key].add(disease_name)


def create_contraindication(tx, medication, disease):
    medication_name = _titleize(medication)
    disease_name = _titleize(disease)
    if not medication_name or not disease_name:
        return

    tx.run(
        """
        MERGE (m:Medication {normalized_name: $medication_normalized})
        SET m.name = coalesce(m.name, $medication_name)
        MERGE (d:Disease {normalized_name: $disease_normalized})
        SET d.name = coalesce(d.name, $disease_name)
        MERGE (m)-[:CONTRAINDICATED_WITH]->(d)
        """,
        medication_name=medication_name,
        medication_normalized=_normalize(medication_name),
        disease_name=disease_name,
        disease_normalized=_normalize(disease_name),
    )


def seed_default_contraindications(
    pairs: Sequence[Any] | Mapping[str, Any] | None = None,
) -> None:
    global _defaults_seeded

    if pairs is None:
        with _seed_lock:
            if _defaults_seeded:
                return
        pair_list = [
            (medication, disease)
            for medication, diseases in DEFAULT_CONTRAINDICATIONS.items()
            for disease in diseases
        ]
    else:
        pair_list = list(_iter_pairs(pairs))

    if not pair_list:
        return

    for medication, disease in pair_list:
        _register_fallback(medication, disease)

    driver = get_graph_driver()
    if driver is None:
        if pairs is None:
            with _seed_lock:
                _defaults_seeded = True
        return

    try:
        with driver.session() as session:
            for medication, disease in pair_list:
                _execute_write(session, create_contraindication, medication, disease)
    except Exception:
        pass
    finally:
        if pairs is None:
            with _seed_lock:
                _defaults_seeded = True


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


def get_contraindications(medication):
    medication_name = str(medication or "").strip()
    medication_normalized = _normalize(medication_name)
    if not medication_normalized:
        return []

    driver = get_graph_driver()
    if driver is not None:
        try:
            with driver.session() as session:
                result = session.run(
                    """
                    MATCH (m:Medication)-[:CONTRAINDICATED_WITH]->(d:Disease)
                    WHERE m.normalized_name = $medication_normalized
                       OR toLower(m.name) = $medication_normalized
                       OR $medication_normalized IN [alias IN coalesce(m.aliases, []) | toLower(alias)]
                    RETURN DISTINCT d.name AS name
                    ORDER BY name
                    """,
                    medication_normalized=medication_normalized,
                )
                values = [
                    str(row.get("name")).strip()
                    for row in result
                    if str(row.get("name") or "").strip()
                ]
                if values:
                    return values
        except Exception:
            pass

    with _fallback_lock:
        return sorted(_fallback_contraindications.get(medication_normalized, set()))
