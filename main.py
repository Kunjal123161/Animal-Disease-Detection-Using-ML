from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI()

# Load model and features
model = joblib.load("animal_disease_rf_model.pkl")
features = joblib.load("features.pkl")

# ✅ Root route (fixes your 404 issue)
@app.get("/")
def home():
    return {"message": "Animal Disease Prediction API is running successfully 🚀"}

# ✅ Optional: structured input (better for demo)
class Symptoms(BaseModel):
    fever: int = 0
    cough: int = 0
    fatigue: int = 0

# ✅ Prediction route
@app.post("/predict")
def predict(symptoms: Symptoms):
    input_data = pd.DataFrame([symptoms.dict()])

    # Ensure all features exist
    for col in features:
        if col not in input_data.columns:
            input_data[col] = 0

    input_data = input_data[features]

    prediction = model.predict(input_data)[0]

    return {"predicted_disease": prediction}