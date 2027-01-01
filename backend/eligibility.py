from __future__ import annotations

from typing import Any, Mapping, Sequence


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _age_in_range(age: int, min_age: int | None, max_age: int | None) -> bool:
    if min_age is not None and age < min_age:
        return False
    if max_age is not None and age > max_age:
        return False
    return True


def _trial_diseases(trial: Mapping[str, Any]) -> list[str]:
    diseases = []
    for key in ("disease", "diseases", "conditions", "required_diseases"):
        diseases.extend(_as_list(trial.get(key)))
    return [item for item in diseases if item]


def _disease_match(trial: Mapping[str, Any], patient_diseases: Sequence[str]) -> bool:
    trial_terms = [_normalize(item) for item in _trial_diseases(trial)]
    if not trial_terms:
        return True

    patient_terms = [_normalize(item) for item in patient_diseases if item]
    if not patient_terms:
        return False

    for trial_term in trial_terms:
        for patient_term in patient_terms:
            if trial_term in patient_term or patient_term in trial_term:
                return True
    return False


def check_eligibility(trial: Mapping[str, Any], patient: Mapping[str, Any] | None) -> bool:
    if not trial:
        return False

    patient = dict(patient or {})
    age = int(float(patient.get("age", 0) or 0))
    min_age = trial.get("min_age")
    max_age = trial.get("max_age")

    try:
        min_age_value = int(float(min_age)) if min_age not in (None, "") else None
    except Exception:
        min_age_value = None

    try:
        max_age_value = int(float(max_age)) if max_age not in (None, "") else None
    except Exception:
        max_age_value = None

    if not _age_in_range(age, min_age_value, max_age_value):
        return False

    status = _normalize(trial.get("status"))
    if status and status not in {"recruiting", "open", "active"}:
        return False

    diseases = patient.get("diseases") or patient.get("conditions") or []
    if isinstance(diseases, str):
        diseases = [diseases]

    if not _disease_match(trial, diseases):
        return False

    return True
