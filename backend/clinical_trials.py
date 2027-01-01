from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from backend.eligibility import check_eligibility


ROOT_DIR = Path(__file__).resolve().parents[1]
TRIALS_PATH = ROOT_DIR / "data" / "clinical_trials.json"


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _coerce_age(age: Any) -> int:
    try:
        if age in (None, ""):
            return 45
        return max(0, int(float(age)))
    except Exception:
        return 45


@lru_cache(maxsize=1)
def load_trials() -> list[Dict[str, Any]]:
    if not TRIALS_PATH.exists():
        return []

    try:
        raw = json.loads(TRIALS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []

    if not isinstance(raw, list):
        return []

    trials: list[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue

        trial = {
            "trial_id": str(item.get("trial_id", "")).strip(),
            "title": str(item.get("title") or item.get("trial_id") or "").strip(),
            "disease": str(item.get("disease") or "").strip(),
            "min_age": item.get("min_age"),
            "max_age": item.get("max_age"),
            "status": str(item.get("status") or "").strip(),
            "phase": str(item.get("phase") or "").strip(),
            "treatment": str(item.get("treatment") or "").strip(),
            "location": str(item.get("location") or "").strip(),
            "inclusion_criteria": item.get("inclusion_criteria", []),
            "exclusion_criteria": item.get("exclusion_criteria", []),
        }
        trials.append(trial)

    return trials


def _trial_search_diseases(trial: Mapping[str, Any]) -> list[str]:
    diseases = _as_list(trial.get("disease"))
    diseases.extend(_as_list(trial.get("diseases")))
    diseases.extend(_as_list(trial.get("conditions")))
    diseases.extend(_as_list(trial.get("required_diseases")))
    return [item for item in diseases if item]


def _patient_diseases(entities: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(entities, Mapping):
        return []

    diseases = _as_list(entities.get("diseases"))
    diseases.extend(_as_list(entities.get("conditions")))
    return [item for item in diseases if item]


def _is_direct_disease_match(trial_terms: Sequence[str], patient_terms: Sequence[str]) -> bool:
    if not trial_terms:
        return True
    if not patient_terms:
        return False

    for trial_term in trial_terms:
        normalized_trial = _normalize(trial_term)
        for patient_term in patient_terms:
            normalized_patient = _normalize(patient_term)
            if normalized_trial in normalized_patient or normalized_patient in normalized_trial:
                return True
    return False


def match_trials(
    entities: Mapping[str, Any] | None,
    age: Any,
) -> list[Dict[str, Any]]:
    trials = load_trials()
    patient_age = _coerce_age(age)
    diseases = _patient_diseases(entities)

    matches: list[Dict[str, Any]] = []
    for trial in trials:
        if not check_eligibility(
            trial,
            {
                "age": patient_age,
                "diseases": diseases,
            },
        ):
            continue

        trial_terms = _trial_search_diseases(trial)
        disease_match = _is_direct_disease_match(trial_terms, diseases)

        age_low = trial.get("min_age")
        age_high = trial.get("max_age")
        match_reason = (
            f"Age {patient_age} fits the {age_low}-{age_high} range"
            if age_low not in (None, "") and age_high not in (None, "")
            else f"Age {patient_age} is compatible with the study"
        )
        if disease_match and diseases:
            match_reason += f" and matches {', '.join(diseases[:2])}"

        matches.append(
            {
                **trial,
                "match_reason": match_reason,
                "patient_age": patient_age,
                "diseases_considered": diseases,
                "disease_match": disease_match,
            }
        )

    matches.sort(
        key=lambda item: (
            str(item.get("disease", "")).lower(),
            str(item.get("trial_id", "")).lower(),
        )
    )
    return matches
