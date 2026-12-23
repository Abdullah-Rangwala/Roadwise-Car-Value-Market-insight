"""FastAPI service that serves the trained model.

Run (from the project root):  PYTHONPATH=src uvicorn carprice.api:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import ROOT, parse_name
from .features import FEATURES, add_features

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
LOG_PATH = Path(os.getenv("PREDICTION_LOG", ROOT / "logs" / "predictions.csv"))

app = FastAPI(title="Used Car Price API", version="2.0.0")
_model = None


class CarInput(BaseModel):
    name: str = Field(..., min_length=2, examples=["Maruti Swift Dzire VDI"],
                      description="Listing title; brand and model are extracted from it")
    year: int = Field(..., ge=1980, le=2026, examples=[2014])
    km_driven: int = Field(..., ge=0, le=500_000, examples=[60000])
    fuel: Literal["Petrol", "Diesel", "CNG", "LPG"]
    seller_type: Literal["Individual", "Dealer", "Trustmark Dealer"]
    transmission: Literal["Manual", "Automatic"]
    owner: int = Field(1, ge=0, le=4, description="1=first owner ... 4=fourth or more, 0=test drive car")
    # Optional: if omitted, the model fills them with the typical (training median) value.
    mileage: Optional[float] = Field(None, gt=0, description="kmpl (km/kg for CNG/LPG)", examples=[23.4])
    engine: Optional[float] = Field(None, gt=0, description="cc", examples=[1248])
    max_power: Optional[float] = Field(None, gt=0, description="bhp", examples=[74])
    seats: Optional[float] = Field(None, ge=2, le=14, examples=[5])


class Prediction(BaseModel):
    predicted_price_inr: int
    brand: str
    car_model: str
    model_version: str


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"Model not found at {MODEL_PATH}. Run training first.")
        _model = joblib.load(MODEL_PATH)
    return _model


def to_features(car: CarInput) -> pd.DataFrame:
    row = car.model_dump()
    row["brand"], row["car_model"] = parse_name(row.pop("name"))
    return add_features(pd.DataFrame([row]))[FEATURES]


def log_request(features: pd.DataFrame) -> None:
    """Append served inputs to a CSV so the drift monitor can compare them to training data."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG_PATH.exists()
    row = features.iloc[0]
    with LOG_PATH.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp"] + FEATURES)
        w.writerow([datetime.now(timezone.utc).isoformat()] + [row[c] for c in FEATURES])


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=Prediction)
def predict(car: CarInput):
    model = get_model()
    X = to_features(car)
    price = float(model.predict(X)[0])
    log_request(X)
    return Prediction(predicted_price_inr=int(round(price, -2)), brand=X.loc[0, "brand"],
                      car_model=X.loc[0, "car_model"], model_version="v2")
