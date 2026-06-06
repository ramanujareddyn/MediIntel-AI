from fastapi import FastAPI, UploadFile, File
import fitz
from backend.recommender import generate_recommendations
from backend.extractor import extract_medical_entities
from backend.rag import search_medical_knowledge

app = FastAPI()


def calculate_risk(entities):

    score = 0

    if float(entities.get("cholesterol", 0)) > 200:
        score += 1

    if float(entities.get("glucose", 0)) > 140:
        score += 1

    return score
def risk_level(score):

    if score == 0:
        return "Low"

    elif score == 1:
        return "Moderate"

    return "High"


@app.post("/upload-report")
async def upload_report(file: UploadFile = File(...)):
    contents = await file.read()

    
    pdf = fitz.open(stream=contents, filetype="pdf")

    extracted_text = ""

    for page in pdf:
        extracted_text += page.get_text()

    entities = extract_medical_entities(extracted_text)
    recommendations = generate_recommendations(entities)

    return {
        "filename": file.filename,
        "entities": entities,
        "risk_score": calculate_risk(entities),
        "risk_level": risk_level(calculate_risk(entities)),
        "recommendations": recommendations
    }


@app.get("/medical-search")
def medical_search(query: str):

    results = search_medical_knowledge(query)
    
    return {
        "query": query,
        "results": results
    }