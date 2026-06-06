import re

def extract_medical_entities(text):

    entities = {}

    hemoglobin = re.search(
        r"Hemoglobin[:\s]+([\d.]+)",
        text,
        re.IGNORECASE
    )

    cholesterol = re.search(
        r"Cholesterol[:\s]+([\d.]+)",
        text,
        re.IGNORECASE
    )

    glucose = re.search(
        r"Glucose[:\s]+([\d.]+)",
        text,
        re.IGNORECASE
    )

    bp = re.search(
        r"Blood Pressure[:\s]+(\d+/\d+)",
        text,
        re.IGNORECASE
    )

    if hemoglobin:
        entities["hemoglobin"] = hemoglobin.group(1)

    if cholesterol:
        entities["cholesterol"] = cholesterol.group(1)

    if glucose:
        entities["glucose"] = glucose.group(1)

    if bp:
        entities["blood_pressure"] = bp.group(1)

    return entities