from backend.rag import search_medical_knowledge

def generate_recommendations(entities):

    recommendations = []

    if "cholesterol" in entities:
        recommendations.extend(
            search_medical_knowledge("cholesterol")
        )

    if "glucose" in entities:
        recommendations.extend(
            search_medical_knowledge("glucose")
        )

    return list(set(recommendations))