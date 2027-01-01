from __future__ import annotations

from typing import Any, Dict, List

from backend.fhir.patient import create_patient
from backend.fhir.observation import create_observation
from backend.fhir.condition import create_condition


def create_bundle(
    patient: Dict[str, Any],
    observations: List[Dict[str, Any]],
    conditions: List[Dict[str, Any]],
):
    return {
        "resourceType": "Bundle",
        "entry": [patient] + observations + conditions,
    }


def build_fhir_bundle_from_entities(
    *,
    patient_id: str,
    patient_name: str,
    entities: Dict[str, Any],
):
    cholesterol = entities.get("cholesterol")
    glucose = entities.get("glucose")

    observations: List[Dict[str, Any]] = []

    if cholesterol is not None and cholesterol != "":
        observations.append(
            create_observation("cholesterol", cholesterol)
        )

    if glucose is not None and glucose != "":
        observations.append(
            create_observation("glucose", glucose)
        )

    conditions: List[Dict[str, Any]] = []
    for disease in entities.get("diseases", []) or []:
        if disease is None or str(disease).strip() == "":
            continue
        conditions.append(create_condition(str(disease)))

    patient = create_patient(patient_id, patient_name)
    return create_bundle(patient, observations, conditions)

