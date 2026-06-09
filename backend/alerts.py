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
