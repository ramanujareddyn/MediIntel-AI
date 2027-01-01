try:  # pragma: no cover - optional dependency
    from fhir.resources.condition import Condition  # type: ignore
except Exception:  # pragma: no cover
    Condition = None


def create_condition(disease: str):
    """Create a minimal FHIR Condition resource."""
    if Condition is None:
        return {
            "resourceType": "Condition",
            "code": {"text": str(disease)},
        }

    condition = Condition.construct()
    condition.code = {"text": str(disease)}
    return condition.dict()

