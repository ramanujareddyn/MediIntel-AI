from __future__ import annotations

from typing import Any, Dict, Iterable, List

from backend.agents.auditor import auditor_agent
from backend.agents.doctor import doctor_agent
from backend.agents.evidence import evidence_agent
from backend.agents.pharmacist import pharmacist_agent
from backend.agents.risk import risk_agent


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _clean_items(values: Iterable[Any]) -> list[str]:
    items: list[str] = []
    seen: set[str] = set()

    for value in values or []:
        item = str(value).strip()
        normalized = item.lower()
        if not item or normalized in seen:
            continue
        seen.add(normalized)
        items.append(item)

    return items


def _format_evidence(items: Iterable[Any]) -> str:
    snippets = _clean_items(items)
    if not snippets:
        return "No supporting evidence snippets found."

    return "\n".join(f"- {snippet}" for snippet in snippets)


def _final_recommendation(risk_level, entities, evidence_items=None):
    evidence_items = list(evidence_items or [])

    cholesterol = _coerce_float(
        entities.get("cholesterol", entities.get("chol", 0))
    )
    blood_pressure = _coerce_float(
        entities.get("blood_pressure", entities.get("trestbps", entities.get("bp", 0)))
    )
    glucose = _coerce_float(
        entities.get("glucose", entities.get("blood_sugar", 0))
    )

    concerns = []
    if cholesterol > 240:
        concerns.append("high cholesterol")
    if blood_pressure > 140:
        concerns.append("elevated blood pressure")
    if glucose > 140:
        concerns.append("elevated glucose")

    evidence_note = ""
    if evidence_items:
        evidence_note = " Evidence supports active cardiometabolic risk management."

    if risk_level == "High":
        if concerns:
            return (
                "High cardiovascular risk with "
                + ", ".join(concerns)
                + ". Recommend urgent evaluation, tighter risk-factor control, and close follow-up."
                + evidence_note
            )
        return (
            "High cardiovascular risk. Recommend urgent evaluation, tighter risk-factor control, and close follow-up."
            + evidence_note
        )

    if risk_level == "Moderate":
        if concerns:
            return (
                "Moderate cardiovascular risk with "
                + ", ".join(concerns)
                + ". Recommend lipid control, lifestyle intervention, and follow-up."
                + evidence_note
            )
        return (
            "Moderate cardiovascular risk. Recommend lipid control, lifestyle intervention, and follow-up."
            + evidence_note
        )

    return (
        "Low cardiovascular risk. Continue healthy lifestyle and routine monitoring."
        + evidence_note
    )


def build_consensus_bundle(entities, risk_level) -> Dict[str, Any]:
    doctor_output = doctor_agent(entities)
    pharmacist_output = pharmacist_agent(entities)
    risk_output = risk_agent(risk_level, entities)
    evidence_docs = evidence_agent(entities.get("diseases", []))
    evidence_output = _format_evidence(evidence_docs)
    auditor_output = auditor_agent(
        [
            doctor_output,
            pharmacist_output,
            risk_output,
            evidence_output,
        ],
        risk_level=risk_level,
        entities=entities,
    )
    final_recommendation = _final_recommendation(
        risk_level,
        entities,
        evidence_docs,
    )

    sections = [
        {"role": "Doctor Agent", "text": doctor_output},
        {"role": "Pharmacist Agent", "text": pharmacist_output},
        {"role": "Risk Analyst Agent", "text": risk_output},
        {"role": "Evidence Agent", "text": evidence_output},
        {"role": "Auditor Agent", "text": auditor_output},
        {"role": "Consensus", "text": final_recommendation},
    ]

    consensus = "\n\n".join(
        f"{section['role']}:\n{section['text']}"
        for section in sections
    )

    agent_outputs = {
        "doctor": doctor_output,
        "diagnostician": doctor_output,
        "pharmacist": pharmacist_output,
        "risk": risk_output,
        "risk_analyst": risk_output,
        "evidence": evidence_output,
        "auditor": auditor_output,
        "final_consensus": final_recommendation,
    }

    return {
        **agent_outputs,
        "consensus": consensus,
        "agent_outputs": agent_outputs,
        "sections": sections,
    }


def generate_consensus(entities, risk_level, return_bundle: bool = False):
    bundle = build_consensus_bundle(entities, risk_level)
    if return_bundle:
        return bundle
    return bundle["consensus"]
