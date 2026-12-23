"""Prediction API with uncertainty and per-patient explanations.  uvicorn diabetes_ml.api:app"""
from __future__ import annotations

import os
from functools import lru_cache

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .data import FEATURES, LABELS
from .models import explain

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.joblib")
app = FastAPI(title="Diabetes progression model", version="2.0.0")


class Patient(BaseModel):
    age: float = Field(ge=18, le=100)
    sex: int = Field(ge=1, le=2)
    bmi: float = Field(ge=12, le=60, description="kg/m²")
    bp: float = Field(ge=50, le=160, description="mean arterial pressure")
    s1: float = Field(ge=50, le=400)
    s2: float = Field(ge=20, le=300)
    s3: float = Field(ge=10, le=120)
    s4: float = Field(ge=1, le=12)
    s5: float = Field(ge=3, le=7)
    s6: float = Field(ge=50, le=150)


@lru_cache
def bundle():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(503, "model not trained; run python -m diabetes_ml.train")
    return joblib.load(MODEL_PATH)


@app.post("/predict")
def predict(p: Patient) -> dict:
    b = bundle()
    x = pd.DataFrame([p.model_dump()])[FEATURES]
    pred = float(b["model"].predict(x)[0])
    contrib = explain(b["model"], b["background"], x).head(4)
    return {"prediction": round(pred, 1),
            "interval": {"level": 1 - b["alpha"], "low": round(pred - b["q"], 1), "high": round(pred + b["q"], 1)},
            "top_drivers": [{"feature": LABELS[f], "effect": round(v, 1)} for f, v in contrib.items()],
            "model": b["name"], "version": b["version"],
            "disclaimer": "Research model, not for clinical use."}
