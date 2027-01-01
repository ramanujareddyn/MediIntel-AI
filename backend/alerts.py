from backend.forecast import (
    cholesterol_forecast,
    forecast_patient_history,
    glucose_forecast,
    risk_forecast,
)


def generate_alerts(
    entities,
    risk_level
):

    alerts = []

    cholesterol = float(
        entities.get(
            "cholesterol",
            0
        ) or 0
    )

    glucose = float(
        entities.get(
            "glucose",
            0
        ) or 0
    )

    if cholesterol > 240:

        alerts.append(
            {
                "severity": "HIGH",
                "message":
                "High Cholesterol Alert"
            }
        )

    if glucose > 140:

        alerts.append(
            {
                "severity": "HIGH",
                "message":
                "Elevated Glucose Alert"
            }
        )

    if risk_level == "High":

        alerts.append(
            {
                "severity": "CRITICAL",
                "message":
                "Immediate Follow-Up Recommended"
            }
        )

    if risk_level == "Moderate":

        alerts.append(
            {
                "severity": "MEDIUM",
                "message":
                "Lifestyle Intervention Recommended"
            }
        )

    return alerts


def early_warning(history):

    warnings = []

    forecast = forecast_patient_history(
        history
    )

    risk = risk_forecast(
        history
    )

    cholesterol = cholesterol_forecast(
        history
    )

    glucose = glucose_forecast(
        history
    )

    if risk == "Risk Increasing":

        warnings.append(
            "Patient risk is increasing."
        )

    if cholesterol == "Cholesterol Rising":

        warnings.append(
            "Cholesterol trend is increasing."
        )

    if glucose == "Glucose Rising":

        warnings.append(
            "Glucose trend is increasing."
        )

    if forecast.get(
        "projected_risk_level"
    ) == "High":

        warnings.append(
            "Patient is projected to reach high risk within the forecast window."
        )

    if not warnings and forecast.get(
        "forecast"
    ) == "Insufficient Data":

        warnings.append(
            "Upload more reports to unlock early warning signals."
        )

    return warnings
