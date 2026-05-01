from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from model import FraudDetectionModel
from utils import prepare_inference_features


class Transaction(BaseModel):
    customer_id: int
    merchant_id: int
    merchant_category: str
    channel: str
    region: str
    device_type: str
    hour: int
    day_of_week: int
    amount: float
    customer_tenure_days: int
    avg_amount_30d: float
    std_amount_30d: float
    txns_24h: int
    txns_7d: int
    txns_30d: int
    minutes_since_prev: float
    distance_from_home_km: float
    foreign_transaction: int
    card_present: int
    is_recurring: int
    credit_utilization: float
    prior_chargebacks: int
    merchant_risk: float


app = FastAPI(title="Fraud Detection API", version="0.1")


def get_model() -> FraudDetectionModel:
    """Lazily load and return the singleton model instance.

    This avoids creating heavy objects at import time which can interfere
    with reload/multiprocessing during development server startup.
    """
    global MODEL
    try:
        MODEL
    except NameError:
        MODEL = FraudDetectionModel.load()
    return MODEL


@app.get("/", tags=["status"])
def status() -> Dict[str, str]:
    return {"status": "ok", "model": "loaded"}


@app.post("/predict", tags=["predict"])
def predict(transactions: List[Transaction]) -> Dict[str, Any]:
    model = get_model()
    df = pd.DataFrame([t.dict() for t in transactions])
    prepared = prepare_inference_features(df, model.artifacts.feature_names)
    probs = model.predict_proba(prepared)
    preds = (probs >= model.threshold).astype(int)

    results: List[Dict[str, Any]] = []
    for p, pr in zip(probs, preds):
        results.append({"probability": float(p), "decision": "FRAUD" if pr == 1 else "ALLOW", "threshold": MODEL.threshold})

    return {"count": len(results), "results": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
