try:  # pragma: no cover - optional dependency
    from fhir.resources.patient import Patient  # type: ignore
except Exception:  # pragma: no cover
    Patient = None


def create_patient(patient_id: str, name: str):
    """Create a minimal FHIR Patient resource."""
    if Patient is None:
        return {
            "resourceType": "Patient",
            "id": str(patient_id),
            "name": [{"text": name}],
        }

    patient = Patient.construct()
    patient.id = str(patient_id)
    patient.name = [{"text": name}]
    return patient.dict()

