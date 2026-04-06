"""
FastAPI Prediction Endpoint

Serves the trained XGBoost RUL model as a REST API.

Endpoints:
    GET  /          — welcome message
    GET  /health    — server health check (standard production practice)
    POST /predict   — accepts sensor readings, returns predicted RUL
    POST /predict/report — same as /predict but returns a PDF diagnostic report

How to run:
    cd industrial-systems-monitoring
    uvicorn api.main:app --reload

Then open http://localhost:8000/docs for interactive API documentation.
"""

import sys
sys.path.append('.')  # so src/ modules are importable when running from project root

import os
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
from pydantic import field_validator
from typing import List
from contextlib import asynccontextmanager

from src.preprocessing import remove_constant_features
from src.feature_engineering import create_rolling_features, create_anomaly_scores, scale_features
from src.report_generator import generate_report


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


# ── Shared prediction logic ────────────────────────────────────────────────────
# Both /predict and /predict/report need the same pipeline.
# Extracting it here avoids copy-pasting the same 20 lines into two endpoints.

def _run_pipeline(request: PredictionRequest):
    """
    Run the full feature engineering + prediction pipeline.
    Returns (predicted_rul, anomaly_score, status, shap_df) or None if not enough rows.
    """
    import shap as shap_lib

    rows = [row.model_dump() for row in request.readings]
    df = pd.DataFrame(rows)
    df['unit_number'] = request.unit_number

    df = create_rolling_features(df)
    df = df.dropna()

    if df.empty:
        return None

    sensor_cols = [c for c in df.columns if c.startswith('sensor_')]
    df['anomaly_score'] = iso_forest.decision_function(df[sensor_cols])

    scale_cols = [c for c in df.columns if c.startswith('sensor_')]
    df[scale_cols] = scaler.transform(df[scale_cols])

    feature_cols = [c for c in df.columns if c not in ['unit_number', 'time_cycle']]
    X = df[feature_cols].iloc[[-1]]

    predicted_rul = float(model.predict(X)[0])
    anomaly_score = float(df['anomaly_score'].iloc[-1])

    if predicted_rul > 50:
        status = "healthy"
    elif predicted_rul > 20:
        status = "warning"
    else:
        status = "critical"

    # SHAP values for the report endpoint
    explainer = shap_lib.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap_df = pd.DataFrame({
        'Feature': feature_cols,
        'SHAP Value': shap_values[0],
    })

    return predicted_rul, anomaly_score, status, shap_df


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predict Remaining Useful Life from recent sensor readings.

    Accepts at least 10 rows of sensor data for one engine.
    Returns predicted RUL, anomaly score, and status label.
    """
    result = _run_pipeline(request)
    if result is None:
        return PredictionResponse(
            unit_number=request.unit_number,
            predicted_rul=-1,
            anomaly_score=0,
            status="error: not enough rows after rolling window — send at least 10"
        )

    predicted_rul, anomaly_score, status, _ = result  # shap_df not needed here

    return PredictionResponse(
        unit_number=request.unit_number,
        predicted_rul=round(predicted_rul, 2),
        anomaly_score=round(anomaly_score, 4),
        status=status,
    )


@app.post("/predict/report")
def predict_report(request: PredictionRequest):
    """
    Same as /predict but returns a PDF diagnostic report instead of JSON.

    Auto-generates the report for all status levels so you can always download it.
    In a real system you might only generate for warning/critical, but for a demo
    this lets you see the report for any engine.

    Returns the PDF as a file download (Content-Disposition: attachment).
    """
    result = _run_pipeline(request)
    if result is None:
        return Response(
            content="Not enough rows after rolling window — send at least 10",
            status_code=422,
        )

    predicted_rul, anomaly_score, status, shap_df = result

    pdf_bytes = generate_report(
        engine_id=request.unit_number,
        predicted_rul=predicted_rul,
        actual_rul=-1,          # actual RUL not available via API (no answer key at runtime)
        anomaly_score=anomaly_score,
        shap_df=shap_df,
        status=status,
    )

    filename = f"engine_{request.unit_number}_diagnostic_report.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )