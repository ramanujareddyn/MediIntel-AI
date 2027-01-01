"""Forecasting helpers for early warning and population health."""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from backend.database import DB_PATH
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


def _row_value(
    row: Any,
    key: str | None = None,
    index: int | None = None,
    default: Any = None,
) -> Any:
    if key is not None:
        try:
            return row[key]
        except Exception:
            pass

    if index is not None:
        try:
            return row[index]
        except Exception:
            pass

    return default


def _series_from_history(history: Iterable[Any], key: str, index: int) -> List[float]:
    return [_coerce_float(_row_value(row, key, index, 0.0)) for row in history]


def _linear_slope(values: Sequence[float]) -> float | None:
    series = [float(value) for value in values]
    if len(series) < 2:
        return None

    try:
        return float(np.polyfit(range(len(series)), series, 1)[0])
    except Exception:
        return None


def _project_value(values: Sequence[float], steps_ahead: int = 1) -> float:
    series = [float(value) for value in values]
    if not series:
        return 0.0
    if len(series) == 1:
        return float(series[-1])

    slope = _linear_slope(series)
    if slope is None:
        return float(series[-1])

    return float(series[-1] + slope * steps_ahead)


def _risk_level_from_score(score: float) -> str:
    rounded = int(round(score))
    if rounded <= 0:
        return "Low"
    if rounded == 1:
        return "Moderate"
    return "High"


def _direction_label(slope: float | None, positive: str, negative: str) -> str:
    if slope is None:
        return "Insufficient Data"
    if slope > 0:
        return positive
    if slope < 0:
        return negative
    return "Stable"


def risk_forecast(history: Iterable[Any]) -> str:
    records = list(history or [])
    risk_values = _series_from_history(records, "risk_score", 3)
    if len(risk_values) < 2:
        return "Insufficient Data"

    slope = _linear_slope(risk_values)
    return _direction_label(slope, "Risk Increasing", "Risk Improving")


def cholesterol_forecast(history: Iterable[Any]) -> str:
    records = list(history or [])
    cholesterol_values = _series_from_history(records, "cholesterol", 1)
    if len(cholesterol_values) < 2:
        return "Insufficient Data"

    slope = _linear_slope(cholesterol_values)
    return _direction_label(slope, "Cholesterol Rising", "Cholesterol Improving")


def glucose_forecast(history: Iterable[Any]) -> str:
    records = list(history or [])
    glucose_values = _series_from_history(records, "glucose", 2)
    if len(glucose_values) < 2:
        return "Insufficient Data"

    slope = _linear_slope(glucose_values)
    return _direction_label(slope, "Glucose Rising", "Glucose Improving")


def forecast_patient_history(
    history: Iterable[Any],
    horizon_steps: int = 3,
    horizon_days: int = 90,
) -> Dict[str, Any]:
    records = list(history or [])
    risk_values = _series_from_history(records, "risk_score", 3)
    cholesterol_values = _series_from_history(records, "cholesterol", 1)
    glucose_values = _series_from_history(records, "glucose", 2)

    if len(records) < 2:
        return {
            "forecast": "Insufficient Data",
            "cholesterol_forecast": "Insufficient Data",
            "glucose_forecast": "Insufficient Data",
            "projected_cholesterol": _project_value(cholesterol_values, horizon_steps),
            "projected_glucose": _project_value(glucose_values, horizon_steps),
            "projected_risk_score": max(0, min(2, int(round(_project_value(risk_values, horizon_steps))))),
            "projected_risk_level": "Unknown",
            "predicted_risk_message": "Insufficient Data",
            "forecast_horizon_days": horizon_days,
            "history_count": len(records),
        }

    risk_slope = _linear_slope(risk_values)
    cholesterol_slope = _linear_slope(cholesterol_values)
    glucose_slope = _linear_slope(glucose_values)

    projected_risk_score = _project_value(risk_values, horizon_steps)
    projected_risk_score_int = max(0, min(2, int(round(projected_risk_score))))
    projected_risk_level = _risk_level_from_score(projected_risk_score_int)

    forecast_direction = _direction_label(risk_slope, "Risk Increasing", "Risk Improving")
    cholesterol_direction = _direction_label(
        cholesterol_slope,
        "Cholesterol Rising",
        "Cholesterol Improving",
    )
    glucose_direction = _direction_label(
        glucose_slope,
        "Glucose Rising",
        "Glucose Improving",
    )

    return {
        "forecast": forecast_direction,
        "cholesterol_forecast": cholesterol_direction,
        "glucose_forecast": glucose_direction,
        "projected_cholesterol": round(_project_value(cholesterol_values, horizon_steps), 1),
        "projected_glucose": round(_project_value(glucose_values, horizon_steps), 1),
        "projected_risk_score": projected_risk_score_int,
        "projected_risk_level": projected_risk_level,
        "predicted_risk_message": f"{projected_risk_level} Risk in {horizon_days} Days",
        "forecast_horizon_days": horizon_days,
        "history_count": len(records),
    }


def _connect() -> sqlite3.Connection:
    ensure_patient_history_table()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def population_forecast() -> Dict[str, Any]:
    with _connect() as conn:
        cursor = conn.execute(
            """
            SELECT
                strftime('%Y-%m', report_date) AS report_month,
                SUM(
                    CASE
                        WHEN LOWER(COALESCE(risk_level, '')) = 'high' THEN 1
                        ELSE 0
                    END
                ) AS high_risk,
                SUM(
                    CASE
                        WHEN LOWER(COALESCE(risk_level, '')) = 'moderate' THEN 1
                        ELSE 0
                    END
                ) AS moderate_risk,
                SUM(
                    CASE
                        WHEN LOWER(COALESCE(risk_level, '')) = 'low' THEN 1
                        ELSE 0
                    END
                ) AS low_risk,
                COUNT(*) AS total_reports
            FROM patient_reports
            WHERE COALESCE(report_date, '') <> ''
            GROUP BY strftime('%Y-%m', report_date)
            ORDER BY strftime('%Y-%m', report_date) ASC
            """
        )
        rows = cursor.fetchall()

    monthly_series: List[Dict[str, Any]] = []
    for row in rows:
        month = str(row["report_month"] or "").strip()
        if not month:
            continue
        monthly_series.append(
            {
                "month": month,
                "high_risk": int(row["high_risk"] or 0),
                "moderate_risk": int(row["moderate_risk"] or 0),
                "low_risk": int(row["low_risk"] or 0),
                "total_reports": int(row["total_reports"] or 0),
            }
        )

    if len(monthly_series) < 2:
        current_high_risk = monthly_series[-1]["high_risk"] if monthly_series else 0
        return {
            "monthly_series": monthly_series,
            "current_period": monthly_series[-1]["month"] if monthly_series else None,
            "previous_period": None,
            "current_high_risk": current_high_risk,
            "previous_high_risk": None,
            "high_risk_growth": None,
            "high_risk_growth_percent": None,
            "projected_high_risk": current_high_risk,
            "population_forecast": "Insufficient Data",
            "warnings": [
                "At least two monthly periods are required to forecast population risk."
            ],
        }

    current_period = monthly_series[-1]
    previous_period = monthly_series[-2]
    current_high_risk = int(current_period["high_risk"])
    previous_high_risk = int(previous_period["high_risk"])
    high_risk_growth = current_high_risk - previous_high_risk
    high_risk_growth_percent = (
        (high_risk_growth / previous_high_risk) * 100 if previous_high_risk else None
    )

    growth_values = [row["high_risk"] for row in monthly_series]
    projected_high_risk = max(0, int(round(_project_value(growth_values, 1))))

    if high_risk_growth > 0:
        population_forecast_label = "High-Risk Population Growing"
        if high_risk_growth_percent is not None:
            warning = (
                "High-risk cases increased by "
                f"{high_risk_growth_percent:.1f}% compared with the previous period."
            )
        else:
            warning = (
                "High-risk cases increased compared with the previous period."
            )
    elif high_risk_growth < 0:
        population_forecast_label = "High-Risk Population Improving"
        if high_risk_growth_percent is not None:
            warning = (
                "High-risk cases decreased by "
                f"{abs(high_risk_growth_percent):.1f}% compared with the previous period."
            )
        else:
            warning = "High-risk cases decreased compared with the previous period."
    else:
        population_forecast_label = "High-Risk Population Stable"
        warning = "High-risk cases are stable compared with the previous period."

    return {
        "monthly_series": monthly_series,
        "current_period": current_period["month"],
        "previous_period": previous_period["month"],
        "current_high_risk": current_high_risk,
        "previous_high_risk": previous_high_risk,
        "high_risk_growth": high_risk_growth,
        "high_risk_growth_percent": (
            round(high_risk_growth_percent, 1)
            if high_risk_growth_percent is not None
            else None
        ),
        "projected_high_risk": projected_high_risk,
        "population_forecast": population_forecast_label,
        "warnings": [warning],
    }
