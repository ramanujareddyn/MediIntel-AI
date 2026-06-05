import joblib

model = joblib.load("models/heart_model.pkl")

def predict_heart_disease(features):
    prediction = model.predict([features])
    return int(prediction[0])