def clinical_chat(question, entities=None):
    entities = entities or {}

    question = (question or "").lower()

    if not question.strip():
        return "Please ask a question about your clinical metrics."

    if "cholesterol" in question:

        value = entities.get(
            "cholesterol",
            "Unknown"
        )

        return (
            f"Your cholesterol level is {value}. "
            "High cholesterol may increase heart disease risk."
        )

    elif "glucose" in question:

        value = entities.get(
            "glucose",
            "Unknown"
        )

        return (
            f"Your glucose level is {value}. "
            "Elevated glucose may indicate diabetes risk."
        )

    elif "hemoglobin" in question:

        value = entities.get(
            "hemoglobin",
            "Unknown"
        )

        return (
            f"Your hemoglobin level is {value}."
        )

    elif "blood pressure" in question or "bp" in question:

        value = entities.get(
            "blood_pressure",
            "Unknown"
        )

        return (
            f"Your blood pressure is {value}."
        )

    return (
        "I can answer questions about cholesterol, glucose, hemoglobin and blood pressure."
    )
