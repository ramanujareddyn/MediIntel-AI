import joblib

model = joblib.load("models/heart_model.pkl")

def predict_heart_disease(features):
    print("Feature count:", len(features))
    prediction = model.predict([features])[0]
    
    # Determine risk level based on prediction
    if prediction == 1:
        risk = "High"
    else:
        risk = "Low"
    
    return {
        "prediction": int(prediction),
        "risk": risk
    }