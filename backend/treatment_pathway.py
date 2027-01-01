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


def _unique(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    items: list[str] = []
    for value in values:
        normalized = _normalize(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        items.append(value)
    return items


def generate_pathway(
    risk_level: str,
    entities: Mapping[str, Any] | None = None,
    trial_matches: Sequence[Mapping[str, Any]] | None = None,
) -> list[str]:
    normalized_risk = _normalize(risk_level)
    diseases = _as_list((entities or {}).get("diseases"))
    cholesterol = (entities or {}).get("cholesterol")
    glucose = (entities or {}).get("glucose")

    def _to_float(value: Any) -> float | None:
        try:
            if value in (None, ""):
                return None
            return float(value)
        except Exception:
            return None

    if normalized_risk == "low":
        pathway = [
            "Healthy diet",
            "Exercise",
            "Annual follow-up",
        ]
    elif normalized_risk == "moderate":
        pathway = [
            "Lifestyle changes",
            "Medication review",
            "Statin evaluation",
            "3-month follow-up",
        ]
    else:
        pathway = [
            "Immediate specialist consultation",
            "Medication optimization",
            "Advanced diagnostic tests",
        ]

    if any(_normalize(disease) == "diabetes" for disease in diseases):
        pathway.append("Monitor HbA1c and reinforce glucose control")
    if any(_normalize(disease) == "hypertension" for disease in diseases):
        pathway.append("Home blood pressure monitoring")
    if any(_normalize(disease) in {"heart disease", "coronary artery disease"} for disease in diseases):
        pathway.append("Cardiology follow-up and cardiac rehabilitation review")
    cholesterol_value = _to_float(cholesterol)
    glucose_value = _to_float(glucose)

    if any(_normalize(disease) == "hyperlipidemia" for disease in diseases) or (
        cholesterol_value is not None and cholesterol_value > 200
    ):
        pathway.append("Review lipid-lowering therapy and statin tolerance")
    if glucose_value is not None and glucose_value > 140:
        pathway.append("Recheck fasting glucose and lifestyle adherence")

    if trial_matches:
        pathway.append(
            f"Review {len(list(trial_matches))} suitable clinical trial(s) with the research team"
        )

    return _unique(pathway)
