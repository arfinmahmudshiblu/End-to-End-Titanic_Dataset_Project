"""FastAPI inference server for the Titanic Survival Prediction model."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "artifacts"))
MODEL_PATH = MODEL_DIR / "model.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

_state: dict = {"model": None, "metadata": {}}


def _load_artifacts() -> None:
    if MODEL_PATH.exists():
        _state["model"] = joblib.load(MODEL_PATH)
    if METADATA_PATH.exists():
        _state["metadata"] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_artifacts()
    yield
    _state["model"] = None


app = FastAPI(
    title="Titanic Survival Prediction API",
    description="End-to-end ML API for predicting Titanic passenger survival.",
    version="1.0.0",
    lifespan=lifespan,
)


class PassengerInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Pclass": 3,
                "Name": "Braund, Mr. Owen Harris",
                "Sex": "male",
                "Age": 22,
                "SibSp": 1,
                "Parch": 0,
                "Ticket": "A/5 21171",
                "Fare": 7.25,
                "Cabin": None,
                "Embarked": "S",
            }
        }
    )

    Pclass: Literal[1, 2, 3] = Field(..., description="Passenger ticket class (1, 2, or 3)")
    Sex: Literal["male", "female"] = Field(..., description="Passenger sex")
    Age: Optional[float] = Field(None, ge=0, le=120, description="Age in years")
    SibSp: int = Field(0, ge=0, description="Number of siblings/spouses aboard")
    Parch: int = Field(0, ge=0, description="Number of parents/children aboard")
    Fare: Optional[float] = Field(None, ge=0, description="Ticket fare")
    Embarked: Optional[Literal["C", "Q", "S"]] = Field("S", description="Port of embarkation (C, Q, S)")
    Name: Optional[str] = Field(None, description="Passenger name (optional, used to extract title)")
    Ticket: Optional[str] = Field(None, description="Ticket number (optional)")
    Cabin: Optional[str] = Field(None, description="Cabin number (optional)")


class PredictionResponse(BaseModel):
    survived: int
    label: str
    survival_probability: float
    model_name: str


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


def _ensure_model_loaded():
    if _state["model"] is None:
        _load_artifacts()
    if _state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact not found at '{MODEL_PATH}'. Run 'python train.py' first.",
        )
    return _state["model"]


@app.get("/")
def root():
    return {
        "message": "Titanic Survival Prediction API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok" if _state["model"] is not None else "model_not_loaded",
        "model_loaded": _state["model"] is not None,
        "model_path": str(MODEL_PATH),
        "model_name": _state["metadata"].get("model_name"),
        "trained_at_utc": _state["metadata"].get("trained_at_utc"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: PassengerInput):
    model = _ensure_model_loaded()
    df = pd.DataFrame([passenger.model_dump()])
    pred = int(model.predict(df)[0])
    proba = float(model.predict_proba(df)[0][1])

    return PredictionResponse(
        survived=pred,
        label="Survived" if pred == 1 else "Did Not Survive",
        survival_probability=round(proba, 4),
        model_name=_state["metadata"].get("model_name", "unknown"),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(passengers: list[PassengerInput]):
    if not passengers:
        raise HTTPException(status_code=400, detail="Input passenger list cannot be empty.")

    model = _ensure_model_loaded()
    df = pd.DataFrame([p.model_dump() for p in passengers])
    preds = model.predict(df)
    probas = model.predict_proba(df)[:, 1]
    model_name = _state["metadata"].get("model_name", "unknown")

    results = [
        PredictionResponse(
            survived=int(pred),
            label="Survived" if int(pred) == 1 else "Did Not Survive",
            survival_probability=round(float(proba), 4),
            model_name=model_name,
        )
        for pred, proba in zip(preds, probas)
    ]

    return BatchPredictionResponse(count=len(results), predictions=results)
