from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_fraud_model.joblib"
CONFIG_PATH = BASE_DIR / "models" / "production_config.json"


model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r") as file:
    config = json.load(file)

threshold = config["decision_threshold"]


app = FastAPI(
    title="Real-Time Transaction Risk & Fraud Detection API",
    version="1.0.0"
)


class Transaction(BaseModel):
    amount: float
    user_avg_amount: float
    user_std_amount: float
    user_median_amount: float
    amount_deviation: float
    transactions_last_1h: int
    is_new_device: int
    is_unusual_location: int
    hour: int
    day_of_week: int
    is_weekend: int
    is_night: int
    log_amount: float
    device_unique_users: int
    payment_method: str
    location: str


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "xgboost"
    }


@app.post("/predict")
def predict(transaction: Transaction):

    input_data = transaction.model_dump()

    input_df = pd.DataFrame([input_data])
    probability = float(
    model.predict_proba(input_df)[0][1])

    decision = (
        "REVIEW"
        if probability >= threshold
        else "APPROVE"
    )

    return {
        "fraud_probability": round(probability, 4),
        "decision": decision,
        "threshold": threshold
    }