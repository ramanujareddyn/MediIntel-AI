import fitz
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel
from backend.database import (
    save_report_db,
    get_reports_db,
    get_dashboard_stats
)
from backend.extractor import extract_medical_entities
from backend.rag import search_medical_knowledge
from backend.recommender import generate_recommendations
from backend.report_generator import generate_pdf_report
from backend.alerts import generate_alerts
from backend.explainer import explain_prediction
from backend.explainer_text import generate_clinical_explanation
from backend.chatbot import clinical_chat
from backend.storage import save_report
from backend.storage import get_reports
from backend.model import predict_heart_disease

app = FastAPI()


class HeartInput(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int


def calculate_risk(entities):

    score = 0

    try:
        if float(entities.get("cholesterol", 0) or 0) > 200:
            score += 1
    except:
        pass

    try:
        if float(entities.get("glucose", 0) or 0) > 140:
            score += 1
    except:
        pass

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

    pdf = fitz.open(
        stream=contents,
        filetype="pdf"
    )

    extracted_text = ""

    for page in pdf:
        extracted_text += page.get_text()

    entities = extract_medical_entities(
        extracted_text
    )

    score = calculate_risk(
        entities
    )

    level = risk_level(
        score
    )

    recommendations = generate_recommendations(
        entities
    )

    try:
        explanation = explain_prediction(
            entities
        )
    except Exception as e:

        explanation = {
            "error": str(e)
        }

    clinical_explanation = (
        generate_clinical_explanation(
            entities,
            level
        )
    )

    alerts = generate_alerts(
        entities,
        level
    )

    generate_pdf_report(
        file.filename,
        score,
        level,
        recommendations
    )
    report_data = {
    "filename": file.filename,
    "risk_score": score,
    "risk_level": level,
    "entities": entities,
    "user": "admin"
    }

    save_report_db(
    file.filename,
    score,
    level,
    "Pending Review"
    )
    save_report(report_data)
    return {
        "filename": file.filename,
        "entities": entities,
        "risk_score": score,
        "risk_level": level,
        "recommendations": recommendations,
        "explanation": explanation,
        "clinical_explanation": clinical_explanation,
        "alerts": alerts
    }


@app.get("/medical-search")
def medical_search(query: str):

    results = search_medical_knowledge(
        query
    )

    return {
        "query": query,
        "results": results
    }
@app.post("/chat")
def chat(data: dict):

    question = data["question"]

    entities = data["entities"]

    answer = clinical_chat(
        question,
        entities
    )

    return {
        "answer": answer
    }
@app.get("/history")
def history():

    return {
        "reports":
        get_reports_db()
    }


@app.get("/dashboard")
def dashboard():

    return get_dashboard_stats()


@app.post("/predict")
def predict(data: HeartInput):
    features = [
        data.age,
        data.sex,
        data.cp,
        data.trestbps,
        data.chol,
        data.fbs,
        data.restecg,
        data.thalach,
        data.exang,
        data.oldpeak,
        data.slope,
        data.ca,
        data.thal
    ]

    result = predict_heart_disease(features)

    return result