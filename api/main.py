"""
FastAPI Prediction Endpoint

Serves the trained XGBoost RUL model as a REST API.

Endpoints:
    GET  /          — welcome message
    GET  /health    — server health check (standard production practice)
    POST /predict   — accepts sensor readings, returns predicted RUL

How to run:
    cd industrial-systems-monitoring
    uvicorn api.main:app --reload

Then open http://localhost:8000/docs for interactive API documentation.
"""

import sys
sys.path.append('.')  # so src/ modules are importable when running from project root

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from pydantic import field_validator
from typing import List
from contextlib import asynccontextmanager

from src.preprocessing import remove_constant_features
from src.feature_engineering import create_rolling_features, create_anomaly_scores, scale_features


# ── Pydantic models (input/output schema) ─────────────────────────────────────
# These define exactly what the API accepts and returns.
# FastAPI uses them to validate requests automatically — if a field is missing
# or the wrong type, FastAPI returns a 422 error before your code even runs.

class SensorRow(BaseModel):
    """One row of sensor data — one time cycle for one engine."""
    time_cycle: int
    op_setting_1: float
    op_setting_2: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_17: float
    sensor_20: float
    sensor_21: float


class PredictionRequest(BaseModel):
    """Full request body: engine ID + list of recent sensor readings."""
    unit_number: int
    readings: List[SensorRow]

    @field_validator('readings')
    def must_have_enough_rows(cls, v):
        if len(v) < 10:
            raise ValueError('Send at least 10 rows for rolling features to work')
        return v


class PredictionResponse(BaseModel):
    """What the API sends back."""
    unit_number: int
    predicted_rul: float
    anomaly_score: float
    status: str  # "healthy", "warning", or "critical"


# ── Model loading ──────────────────────────────────────────────────────────────
# Models are loaded ONCE when the server starts — not on every request.
# Loading from disk takes ~1 second. If you did it per request on a busy server,
# it would be unusable. Load once, reuse forever.

model = None
scaler = None
iso_forest = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs on server startup and shutdown."""
    global model, scaler, iso_forest
    model = joblib.load('models/xgboost_rul_predictor.pkl')
    scaler = joblib.load('models/feature_scaler.pkl')
    iso_forest = joblib.load('models/isolation_forest.pkl')
    print("Model, scaler, and isolation forest loaded successfully.")
    yield  # server runs here
    # anything after yield runs on shutdown (cleanup if needed)


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Industrial Engine RUL Predictor",
    description="Predicts Remaining Useful Life of turbofan engines from sensor readings.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Welcome message — confirms the API is reachable."""
    return {
        "message": "Industrial Engine RUL Predictor",
        "docs": "http://localhost:8000/docs",
    }


@app.get("/health")
def health():
    """
    Health check endpoint.

    Standard practice in every production API. Load balancers and
    monitoring systems ping this every few seconds to confirm the
    server is alive. Returns 200 OK if everything is fine.
    """
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predict Remaining Useful Life from recent sensor readings.

    Accepts at least 10 rows of sensor data for one engine.
    Runs the full feature engineering pipeline and returns predicted RUL.
    """
    # Convert the list of SensorRow objects into a DataFrame
    rows = [row.model_dump() for row in request.readings]
    df = pd.DataFrame(rows)
    df['unit_number'] = request.unit_number

    # Run feature engineering (same pipeline as training)
    df = create_rolling_features(df)

    # Drop NaN rows from rolling window
    df = df.dropna()

    if df.empty:
        return PredictionResponse(
            unit_number=request.unit_number,
            predicted_rul=-1,
            anomaly_score=0,
            status="error: not enough rows (send at least 10)"
        )

    # Compute anomaly score using the saved Isolation Forest
    # Must include rolling feature columns — that is what iso_forest was trained on
    sensor_cols = [c for c in df.columns if c.startswith('sensor_')]
    df['anomaly_score'] = iso_forest.decision_function(df[sensor_cols])

    # Scale only sensor + rolling columns (same columns the scaler was fit on during training)
    # anomaly_score and op_setting columns go to the model unscaled
    scale_cols = [c for c in df.columns if c.startswith('sensor_')]
    df[scale_cols] = scaler.transform(df[scale_cols])

    # All features the model was trained on (exclude unit_number and time_cycle only)
    feature_cols = [c for c in df.columns if c not in ['unit_number', 'time_cycle']]

    # Predict on the last row (most recent reading)
    X = df[feature_cols].iloc[[-1]]
    predicted_rul = float(model.predict(X)[0])
    anomaly_score = float(df['anomaly_score'].iloc[-1])

    # Determine status label
    if predicted_rul > 50:
        status = "healthy"
    elif predicted_rul > 20:
        status = "warning"
    else:
        status = "critical"

    return PredictionResponse(
        unit_number=request.unit_number,
        predicted_rul=round(predicted_rul, 2),
        anomaly_score=round(anomaly_score, 4),
        status=status,
    )