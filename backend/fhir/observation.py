try:  # pragma: no cover - optional dependency
    from fhir.resources.observation import Observation  # type: ignore
except Exception:  # pragma: no cover
    Observation = None


def create_observation(code: str, value):
    """Create a minimal FHIR Observation resource."""
    if Observation is None:
        return {
            "resourceType": "Observation",
            "status": "final",
            "code": {"text": code},
            "valueString": str(value),
        }

    observation = Observation.construct()
    observation.status = "final"
    observation.code = {"text": code}

    # Keep it simple for now (string value), matching the task example.
    observation.valueString = str(value)

    return observation.dict()

