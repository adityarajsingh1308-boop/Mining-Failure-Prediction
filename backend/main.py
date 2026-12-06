
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
import json
import os

app = FastAPI(
    title="MineGuard AI",
    description="Mining Equipment Failure Prediction API",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(ROOT_DIR, "models", "xgboost_model.pkl")
META_PATH = os.path.join(ROOT_DIR, "models", "metadata.json")

model = joblib.load(MODEL_PATH)

with open(META_PATH) as f:
    metadata = json.load(f)

THRESHOLD = metadata["threshold"]
FEATURES = metadata["features"]

class SensorInput(BaseModel):
    machine_type: str = "L"
    air_temperature: float = Field(..., ge=250, le=350)
    process_temperature: float = Field(..., ge=250, le=400)
    rotational_speed: float = Field(..., gt=0, le=10000)
    torque: float = Field(..., ge=0, le=200)
    tool_wear: float = Field(..., ge=0, le=300)

@app.get("/api/health")
def health():
    return {"status": "online", "model": "XGBoost"}

@app.post("/api/predict")
def predict(data: SensorInput):

    values = {
        "Type": data.machine_type,
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear
    }

    values["Type"] = {"L": 0, "M": 1, "H": 2}[values["Type"]]

    input_df = pd.DataFrame([values])
    input_df = input_df[FEATURES]

    input_df.columns = [f"feature_{i}" for i in range(input_df.shape[1])]

    probability = float(model.predict_proba(input_df)[0][1])
    prediction = int(probability >= THRESHOLD)

    if probability < 0.25:
        risk = "LOW"
    elif probability < 0.50:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    return {
        "failure_probability": round(probability * 100, 2),
        "prediction": prediction,
        "risk_level": risk,
        "threshold": THRESHOLD,
        "recommendation": (
            "Schedule equipment inspection immediately."
            if prediction else
            "Continue normal monitoring."
        )
    }

frontend_path = os.path.join(ROOT_DIR, "frontend")
app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
