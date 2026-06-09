def generate_clinical_explanation(
    entities,
    risk_level
):

    explanations = []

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

    if cholesterol > 200:

        explanations.append(
            "High cholesterol may increase heart disease risk."
        )

    if glucose > 140:

        explanations.append(
            "Elevated glucose may indicate diabetes-related cardiovascular risk."
        )

    if not explanations:

        explanations.append(
            "No major abnormalities detected from extracted report values."
        )

    explanations.append(
        f"Overall predicted risk level is {risk_level}."
    )

    return explanations
