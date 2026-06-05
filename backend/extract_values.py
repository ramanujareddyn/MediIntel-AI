import re

def extract_medical_values(text):

    values = {}

    chol = re.search(
        r'cholesterol[: ]+(\d+)',
        text,
        re.IGNORECASE
    )

    if chol:
        values["cholesterol"] = int(
            chol.group(1)
        )

    return values