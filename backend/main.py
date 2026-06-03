from fastapi import FastAPI

app = FastAPI()

# Home route
@app.get("/")
def home():
    return {"message": "MediIntel AI Backend Running"}

# About route
@app.get("/about")
def about():
    return {"project": "Healthcare AI Assistant"}

# Dynamic route
@app.get("/patient/{patient_id}")
def get_patient(patient_id: int):
    return {"patient_id": patient_id}

# Query parameter route
@app.get("/predict")
def predict(age: int, cholesterol: int):

    if cholesterol > 200:
        risk = "High"
    else:
        risk = "Low"

    return {
        "age": age,
        "cholesterol": cholesterol,
        "risk": risk
    }