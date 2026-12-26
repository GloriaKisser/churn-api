"""Step 4: serve the model. Run: uvicorn churn.api:app"""
import json
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from churn.data import ARTIFACTS, FEATURES
from churn.store import save_outcome, save_prediction

YesNo = Literal["Yes", "No"]
Addon = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """Bad types, unknown categories and unknown fields are rejected with a 422."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "tenure": 2, "MonthlyCharges": 85.5, "TotalCharges": 171.0,
        "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No",
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check"}})

    tenure: int = Field(ge=0, le=1200, description="Months as a customer")
    MonthlyCharges: float = Field(ge=0, allow_inf_nan=False)
    TotalCharges: float = Field(ge=0, allow_inf_nan=False)
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Addon
    OnlineBackup: Addon
    DeviceProtection: Addon
    TechSupport: Addon
    StreamingTV: Addon
    StreamingMovies: Addon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]


class Prediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    prediction_id: str
    churn_probability: float
    will_churn: bool
    model_version: str


class Outcome(BaseModel):
    prediction_id: str
    churned: bool


@asynccontextmanager
async def lifespan(app):
    # Load once at startup. If the model is missing, fail now, not on a request.
    app.state.model = joblib.load(ARTIFACTS / "model.joblib")
    app.state.info = json.loads((ARTIFACTS / "metrics.json").read_text())
    yield


app = FastAPI(title="Customer Churn API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.info["model_version"]}


@app.get("/model-info")
def model_info(request: Request):
    return request.app.state.info


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer, request: Request):
    info, features = request.app.state.info, customer.model_dump()
    row = pd.DataFrame([features])[FEATURES]
    probability = float(request.app.state.model.predict_proba(row)[0, 1])
    prediction_id = str(uuid.uuid4())
    save_prediction(prediction_id, info["model_version"], features, probability)
    return Prediction(prediction_id=prediction_id,
                      churn_probability=round(probability, 4),
                      will_churn=probability >= info["threshold"],
                      model_version=info["model_version"])


@app.post("/feedback")
def feedback(outcome: Outcome):
    """Record what really happened, once it is known."""
    if not save_outcome(outcome.prediction_id, outcome.churned):
        raise HTTPException(404, "Unknown prediction_id")
    return {"status": "recorded"}
