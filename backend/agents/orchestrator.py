from __future__ import annotations

from backend.agents.consensus import generate_consensus


def run_agents(entities, risk_level):
    return generate_consensus(entities, risk_level)
