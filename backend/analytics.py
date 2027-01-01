"""Predictive analytics for longitudinal patient monitoring."""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List

from backend.database import DB_PATH
from backend.forecast import population_forecast as build_population_forecast
from backend.history import ensure_patient_history_table


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except Exception:
        return default


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except Exception:
        return default


def _risk_level_from_score(score: float) -> str:
    rounded = int(round(score))
    if rounded <= 0:
        return "Low"
    if rounded == 1:
        return "Moderate"
    return "High"


def _trend_label(delta: float, threshold: float = 0.25) -> str:
    if delta < -threshold:
        return "Improving"
    if delta > threshold:
        return "Worsening"
    return "Stable"


def _project_next(values: List[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[-1])

    deltas = [curr - prev for prev, curr in zip(values, values[1:])]
    average_delta = sum(deltas) / len(deltas)
    return float(values[-1] + average_delta)


def analyze_patient_history(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    records = list(history or [])
    if not records:
        return {
            "report_count": 0,
            "first_report_date": None,
            "latest_report_date": None,
            "cholesterol_change": 0.0,
            "glucose_change": 0.0,
            "risk_score_change": 0,
            "cholesterol_trend": "No data",
            "glucose_trend": "No data",
            "risk_trend": "No data",
            "forecast_direction": "Insufficient data",
            "projected_cholesterol": 0.0,
            "projected_glucose": 0.0,
            "projected_risk_score": 0,
            "projected_risk_level": "Unknown",
            "insights": [
                "Upload multiple reports for the same patient to unlock trend analysis."
            ],
        }

    first = records[0]
    latest = records[-1]

    first_cholesterol = _coerce_float(first.get("cholesterol"))
    latest_cholesterol = _coerce_float(latest.get("cholesterol"))
    first_glucose = _coerce_float(first.get("glucose"))
    latest_glucose = _coerce_float(latest.get("glucose"))
    first_risk = _coerce_int(first.get("risk_score"))
    latest_risk = _coerce_int(latest.get("risk_score"))

    cholesterol_change = latest_cholesterol - first_cholesterol
    glucose_change = latest_glucose - first_glucose
    risk_score_change = latest_risk - first_risk

    projected_cholesterol = _project_next(
        [_coerce_float(row.get("cholesterol")) for row in records]
    )
    projected_glucose = _project_next(
        [_coerce_float(row.get("glucose")) for row in records]
    )
    projected_risk_score = _project_next(
        [_coerce_float(row.get("risk_score")) for row in records]
    )
    projected_risk_score_int = max(0, min(2, int(round(projected_risk_score))))

    insights: List[str] = []

    if cholesterol_change < 0:
        insights.append(
            f"Cholesterol improved by {abs(cholesterol_change):.1f} mg/dL since the first report."
        )
    elif cholesterol_change > 0:
        insights.append(
            f"Cholesterol increased by {cholesterol_change:.1f} mg/dL since the first report."
        )
    else:
        insights.append("Cholesterol has remained stable across the available reports.")

    if glucose_change < 0:
        insights.append(
            f"Glucose improved by {abs(glucose_change):.1f} mg/dL since the first report."
        )
    elif glucose_change > 0:
        insights.append(
            f"Glucose increased by {glucose_change:.1f} mg/dL since the first report."
        )
    else:
        insights.append("Glucose has remained stable across the available reports.")

    if risk_score_change < 0:
        insights.append("Risk score trend is improving.")
    elif risk_score_change > 0:
        insights.append("Risk score trend is worsening.")
    else:
        insights.append("Risk score has been stable.")

    if projected_risk_score_int < latest_risk:
        forecast_direction = "Improving"
    elif projected_risk_score_int > latest_risk:
        forecast_direction = "Worsening"
    else:
        forecast_direction = "Stable"

    if forecast_direction == "Improving":
        insights.append("Forecast suggests the next report may show lower risk.")
    elif forecast_direction == "Worsening":
        insights.append("Forecast suggests the next report may show higher risk.")
    else:
        insights.append("Forecast suggests the next report may remain stable.")

    return {
        "report_count": len(records),
        "first_report_date": first.get("report_date"),
        "latest_report_date": latest.get("report_date"),
        "latest_cholesterol": latest_cholesterol,
        "latest_glucose": latest_glucose,
        "latest_risk_score": latest_risk,
        "latest_risk_level": latest.get("risk_level", "Unknown"),
        "cholesterol_change": round(cholesterol_change, 1),
        "glucose_change": round(glucose_change, 1),
        "risk_score_change": risk_score_change,
        "cholesterol_trend": _trend_label(cholesterol_change),
        "glucose_trend": _trend_label(glucose_change),
        "risk_trend": _trend_label(risk_score_change),
        "forecast_direction": forecast_direction,
        "projected_cholesterol": round(projected_cholesterol, 1),
        "projected_glucose": round(projected_glucose, 1),
        "projected_risk_score": projected_risk_score_int,
        "projected_risk_level": _risk_level_from_score(projected_risk_score_int),
        "insights": insights,
    }


def _connect() -> sqlite3.Connection:
    ensure_patient_history_table()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def total_patients() -> int:
    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT COUNT(DISTINCT patient_id)
            FROM patient_reports
            WHERE COALESCE(patient_id, '') <> ''
            """
        )
        row = cursor.fetchone()

    return int(row[0] if row and row[0] is not None else 0)


def risk_distribution() -> list[list[Any]]:
    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT
                risk_level,
                COUNT(*) AS risk_count
            FROM patient_reports
            GROUP BY risk_level
            ORDER BY risk_count DESC, risk_level ASC
            """
        )
        rows = cursor.fetchall()

    return [[row["risk_level"], int(row["risk_count"])] for row in rows]


def average_cholesterol() -> float:
    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT AVG(cholesterol)
            FROM patient_reports
            """
        )
        row = cursor.fetchone()

    avg_value = row[0] if row and row[0] is not None else 0.0
    return round(float(avg_value), 2)


def average_glucose() -> float:
    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT AVG(glucose)
            FROM patient_reports
            """
        )
        row = cursor.fetchone()

    avg_value = row[0] if row and row[0] is not None else 0.0
    return round(float(avg_value), 2)


def top_diseases(limit: int = 5) -> list[list[Any]]:
    try:
        limit_value = max(1, min(int(limit), 20))
    except Exception:
        limit_value = 5

    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT
                COALESCE(canonical_name, entity_text) AS disease_name,
                COUNT(*) AS disease_count
            FROM medical_entities
            WHERE LOWER(COALESCE(label, '')) = 'disease'
               OR LOWER(COALESCE(entity_type, '')) = 'disease'
            GROUP BY COALESCE(canonical_name, entity_text)
            ORDER BY disease_count DESC, disease_name ASC
            LIMIT ?
            """,
            (limit_value,),
        )
        rows = cursor.fetchall()

    return [[row["disease_name"], int(row["disease_count"])] for row in rows]


def build_population_analytics() -> Dict[str, Any]:
    risk_rows = risk_distribution()
    total_risk_cases = sum(int(row[1]) for row in risk_rows) or 0
    high_risk = 0
    moderate_risk = 0
    low_risk = 0

    for risk_level, count in risk_rows:
        normalized = str(risk_level or "").strip().lower()
        if normalized == "high":
            high_risk = int(count)
        elif normalized == "moderate":
            moderate_risk = int(count)
        elif normalized == "low":
            low_risk = int(count)

    avg_chol = average_cholesterol()
    avg_glucose = average_glucose()
    top_disease_rows = top_diseases()
    population_trend = build_population_forecast()

    insights: List[str] = []
    if avg_chol > 200:
        insights.append("Population average cholesterol is above recommended levels.")
    else:
        insights.append("Population average cholesterol is within a healthier range.")

    if high_risk > moderate_risk and high_risk > low_risk:
        insights.append("High-risk patients are the largest group and need active follow-up.")
    elif low_risk > high_risk and low_risk > moderate_risk:
        insights.append("Low-risk patients make up the largest group.")

    if top_disease_rows:
        insights.append(f"Top disease burden: {top_disease_rows[0][0]}.")

    population_warnings = population_trend.get("warnings", []) or []
    for warning in population_warnings:
        if warning not in insights:
            insights.append(warning)

    return {
        "patients": total_patients(),
        "total_patient_reports": total_risk_cases,
        "risk_distribution": risk_rows,
        "average_cholesterol": avg_chol,
        "average_glucose": avg_glucose,
        "high_risk": high_risk,
        "moderate_risk": moderate_risk,
        "low_risk": low_risk,
        "top_diseases": top_disease_rows,
        "population_forecast": population_trend,
        "high_risk_growth": population_trend.get("high_risk_growth"),
        "high_risk_growth_percent": population_trend.get("high_risk_growth_percent"),
        "current_high_risk_period": population_trend.get("current_period"),
        "previous_high_risk_period": population_trend.get("previous_period"),
        "insights": insights,
    }
