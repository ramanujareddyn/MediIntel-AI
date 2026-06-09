def create_features(entities):

    features = {}

    features["high_cholesterol"] = (
        float(
            entities.get(
                "cholesterol",
                0
            ) or 0
        ) > 200
    )

    features["high_glucose"] = (
        float(
            entities.get(
                "glucose",
                0
            ) or 0
        ) > 140
    )

    features["has_diabetes"] = (
        "diabetes"
        in entities.get(
            "diseases",
            []
        )
    )

    return features
