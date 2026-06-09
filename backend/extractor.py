import re

DISEASES = [
    "diabetes",
    "hypertension",
    "heart disease",
    "anemia"
]

SYMPTOMS = [
    "chest pain",
    "fatigue",
    "shortness of breath",
    "dizziness"
]

MEDICATIONS = [
    "aspirin",
    "metformin",
    "atorvastatin"
]

def extract_medical_entities(text):

    entities = {}

    hemoglobin = re.search(
        r"hemoglobin[:\s]+(\d+)",
        text,
        re.IGNORECASE
    )

    cholesterol = re.search(
        r"cholesterol[:\s]+(\d+)",
        text,
        re.IGNORECASE
    )

    glucose = re.search(
        r"glucose[:\s]+(\d+)",
        text,
        re.IGNORECASE
    )

    entities["hemoglobin"] = (
        hemoglobin.group(1)
        if hemoglobin
        else None
    )

    entities["cholesterol"] = (
        cholesterol.group(1)
        if cholesterol
        else None
    )

    entities["glucose"] = (
        glucose.group(1)
        if glucose
        else None
    )

    entities["diseases"] = [
        disease
        for disease in DISEASES
        if disease.lower() in text.lower()
    ]

    entities["symptoms"] = [
        symptom
        for symptom in SYMPTOMS
        if symptom.lower() in text.lower()
    ]

    entities["medications"] = [
        medicine
        for medicine in MEDICATIONS
        if medicine.lower() in text.lower()
    ]

    return entities