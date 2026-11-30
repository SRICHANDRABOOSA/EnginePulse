# EnginePulse: Predictive Maintenance & Engine Health Monitoring

An end-to-end ML pipeline for predicting Remaining Useful Life (RUL) of turbofan jet engines using NASA's CMAPSS sensor dataset. Raw sensor readings go in; a tuned XGBoost model with SHAP explainability, MLflow experiment tracking, an interactive Streamlit dashboard, a FastAPI REST endpoint, and an auto-generated PDF diagnostic report come out. The full system runs with one command via Docker.

![Engine Health Dashboard](assets/dashboard_engine_health.png)

---

## Results

| Model | RMSE | Train-Test Gap | Key Insight |
|-------|------|---------------|-------------|
| Linear Regression | 53.50 | - | Simplest baseline |
| Random Forest | 51.33 | 36.8 | Better algorithm, barely helped |
| RF + RUL Clipping | 19.31 | 12.6 | **Domain knowledge = biggest win (-62%)** |
| RF + Rolling Features | 19.09 | 12.8 | Marginal improvement from trends |
| RF + Anomaly Score | 19.07 | - | Replaced sensors, didn't add new signal |
| XGBoost (default) | 19.82 | 10.2 | Worse than RF without tuning |
| **XGBoost (tuned)** | **18.83** | **2.0** | **Best accuracy AND best generalization** |

![MLflow experiment comparison](assets/mlflow_experiment_comparison.png)

**Key findings:**
- **Domain knowledge > algorithms > features.** RUL clipping (a domain insight) gave 62% RMSE reduction. Changing algorithms gave ~2%.
- **XGBoost's real win is generalization.** RF memorized training data (gap 12.6). Tuned XGBoost generalizes consistently (gap 2.0) — far more trustworthy for production.
- **SHAP revealed what RMSE couldn't.** Rolling features showed only 1% RMSE improvement, but SHAP analysis showed XGBoost relies on them as 3 of its top 4 inputs. The model fundamentally restructured how it makes decisions.

---

## System Overview

```
NASA C-MAPSS Data
      |
      v
Feature Engineering (rolling stats, anomaly score)
      |
      v
XGBoost Model (tuned, MLflow-tracked)
      |
      +---> FastAPI /predict  --> JSON response (RUL, anomaly score, status)
      |
      +---> FastAPI /predict/report  --> PDF diagnostic report (German DIN format)
      |
      +---> Streamlit Dashboard  --> 3-page interactive monitoring app
```

Both services containerised with Docker — `docker compose up --build` starts everything.

---

## Why This Project?

Industrial systems share a common challenge: **failures develop gradually, hidden inside noisy sensor data.** Simple threshold rules miss them. This project demonstrates a practical approach:

| Challenge | Approach |
|-----------|----------|
| High-dimensional sensor streams | Feature selection + rolling window features |
| Gradual degradation patterns | Rolling statistics to capture drift over time |
| Predicting *when* failure occurs | RUL regression, not binary classification |
| Model trustworthiness | Train-test gap analysis + SHAP explainability |
| Operator communication | Auto-generated PDF report in business format |

---

## Dataset

The [NASA CMAPSS](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6/about_data) dataset — industry-standard benchmark for predictive maintenance research.

| Scenario | Engines | Operating Conditions | Fault Modes | Status |
|----------|---------|---------------------|-------------|--------|
| **FD001** | 100 | 1 (Sea Level) | 1 (HPC Degradation) | **Completed** |
| FD002 | 260 | 6 | 1 | Future work |
| FD003 | 100 | 1 | 2 (HPC + Fan) | Future work |
| FD004 | 248 | 6 | 2 | Future work |

Each row: `unit_id | time_cycle | 3 operational settings | 21 sensor readings`

---

## Project Structure

```
industrial-systems-monitoring/
│
├── data/
│   ├── raw/                          # NASA CMAPSS source data
│   └── processed/                    # Cleaned, feature-engineered data
│
├── notebooks/                        # Research & experimentation (run in order)
│   ├── 01_data_exploration.ipynb     # EDA, sensor correlations, system understanding
│   ├── 02_preprocessing.ipynb        # Cleaning, RUL creation, train/test split
│   ├── 03_baseline_model.ipynb       # LR + RF baselines, RUL clipping discovery
│   ├── 04_feature_engineering.ipynb  # Rolling window features, impact analysis
│   ├── 05_anomaly_detection.ipynb    # Isolation Forest, anomaly score as feature
│   ├── 06_final_model.ipynb          # XGBoost + GridSearchCV + SHAP analysis
│   └── 07_mlflow_tracking.ipynb      # All model runs logged to MLflow
│
├── src/                              # Production-ready Python modules
│   ├── data_loader.py                # Load raw data, assign column names
│   ├── preprocessing.py              # Clean, create RUL, clip, split by engine
│   ├── feature_engineering.py        # Rolling features, anomaly scoring, scaling
│   ├── models.py                     # Train, tune, save/load models
│   ├── evaluation.py                 # Metrics, diagnostic plots, SHAP
│   └── report_generator.py          # PDF diagnostic report (German DIN layout)
│
├── api/
│   └── main.py                       # FastAPI — /predict, /predict/report, /health
│
├── dashboard/
│   └── app.py                        # Streamlit monitoring dashboard (3 pages)
│
├── models/                           # Saved trained models (.pkl) — committed for reproducibility
├── assets/                           # Screenshots for README
├── Dockerfile.api                    # Container definition for FastAPI service
├── Dockerfile.dashboard              # Container definition for Streamlit service
├── docker-compose.yml                # Orchestrates both services together
├── requirements.txt
└── README.md
```

---

## Methodology

### Phase 1: Exploration
- Profiled 20,631 rows across 26 features
- Identified 7 constant features (zero variance) for removal
- Discovered sensor_11, sensor_4, sensor_9 as strongest degradation indicators

### Phase 2: Preprocessing
- Removed constant features (26 → 19 columns)
- Created RUL target: `max(time_cycle) - current_time_cycle` per engine
- Split by engine ID — not random rows — to prevent data leakage
- Fit scaler on training data only, transform both sets

### Phase 3: Baseline Models
- Linear Regression: RMSE 53.50 (underfits, but establishes the floor)
- Random Forest: RMSE 51.33 (non-linear, barely better)
- **RUL Clipping at 125:** RMSE 19.31 — the key domain insight: healthy engines (RUL > 125) are interchangeable for training. This single decision gave 62% improvement.

### Phase 4: Feature Engineering
- Rolling mean and std (window=5) for top 3 sensors
- Isolation Forest anomaly score trained on healthy engines (RUL > 100)
- RMSE improvement was marginal, but SHAP later revealed these features became the model's primary inputs

### Phase 5: Final Model
- XGBoost with GridSearchCV (54 combinations, 3-fold CV)
- Best params: `learning_rate=0.01, max_depth=5, n_estimators=300, subsample=0.8`
- **RMSE: 18.83, Gap: 2.0** — best accuracy AND generalization
- SHAP analysis: anomaly_score is #1 feature, rolling means are #2-4, raw sensor values near zero impact

---

## Key Learnings

1. **Baseline first, always.** Without a baseline, you cannot measure improvement. Without a scoreboard, you are guessing.

2. **Domain knowledge outperforms algorithm sophistication.** RUL clipping gave 62% improvement. Switching from RF to XGBoost gave ~2%.

3. **RMSE does not tell the whole story.** The train-test gap reveals trustworthiness. SHAP reveals decision logic. Both matter more than a single metric.

4. **Features that do not improve RMSE can still restructure the model.** Rolling features showed 1% RMSE gain but became 3 of XGBoost's top 4 inputs per SHAP.

5. **Default hyperparameters are rarely optimal.** Default XGBoost (RMSE 19.82) was worse than RF (19.07). Tuned XGBoost (18.83) beat everything.

---

## Technology Stack

| Category | Tools |
|----------|-------|
| Data Processing | Pandas, NumPy |
| Machine Learning | scikit-learn, XGBoost |
| Anomaly Detection | Isolation Forest (sklearn) |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Dashboard | Streamlit + Plotly |
| Visualization | Matplotlib, Plotly |
| Model Persistence | joblib |
| Report Generation | fpdf2 (German DIN layout) |
| API | FastAPI + uvicorn |
| Containerisation | Docker, docker-compose |
| Version Control | Git, GitHub |

---

## How to Run

### Option 1: Docker (Recommended)

No Python environment setup required. Trained models are committed to the repo so Docker builds work immediately.

```bash
git clone https://github.com/Dr-DKP/industrial-systems-monitoring.git
cd industrial-systems-monitoring
docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

### Option 2: Local (without Docker)

```bash
git clone https://github.com/Dr-DKP/industrial-systems-monitoring.git
cd industrial-systems-monitoring

python -m venv venv
source venv/bin/activate  # Linux/Mac

pip install -r requirements.txt

# Run the Streamlit dashboard
streamlit run dashboard/app.py

# Run the FastAPI prediction endpoint (separate terminal)
uvicorn api.main:app --reload
```

---

## API Endpoints

**Start the server:**
```bash
uvicorn api.main:app --reload
# Open http://localhost:8000/docs for interactive API docs
```

**Predict RUL for an engine (POST /predict):**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "unit_number": 1,
    "readings": [
      {"time_cycle": 1, "op_setting_1": 0.0023, "op_setting_2": 0.0003,
       "sensor_2": 643.02, "sensor_3": 1585.29, "sensor_4": 1398.21,
       "sensor_6": 21.61, "sensor_7": 553.9, "sensor_8": 2388.04,
       "sensor_9": 9050.17, "sensor_11": 47.2, "sensor_12": 521.72,
       "sensor_13": 2388.03, "sensor_14": 8125.55, "sensor_15": 8.4052,
       "sensor_17": 392, "sensor_20": 38.86, "sensor_21": 23.3735}
    ]
  }'
```

**Response:**
```json
{
  "unit_number": 1,
  "predicted_rul": 118.38,
  "anomaly_score": 0.087,
  "status": "healthy"
}
```

Status labels: `healthy` (RUL > 50), `warning` (RUL 20-50), `critical` (RUL < 20).

**Download a PDF diagnostic report (POST /predict/report):**
```bash
curl -X POST http://localhost:8000/predict/report \
  -H "Content-Type: application/json" \
  -d @your_payload.json \
  --output engine_report.pdf
```

Returns a PDF in German DIN business format: numbered sections, SHAP feature table, status-coloured banner, and recommended maintenance action. Also downloadable directly from the dashboard SHAP Explainability page.

![FastAPI interactive docs](assets/fastapi_docs.png)

---

## Dashboard & Reports

| Engine Health + Anomaly Timeline | RUL Prediction |
|---|---|
| ![Engine Health](assets/dashboard_engine_health.png) | ![RUL Prediction](assets/dashboard_rul_prediction.png) |

| SHAP Explainability (Healthy) | SHAP Explainability (Critical) |
|---|---|
| ![SHAP Healthy](assets/dashboard_shap.png) | ![SHAP Critical](assets/dashboard_anomaly.png) |

**PDF Diagnostic Report** — auto-generated on the SHAP page or via the `/predict/report` API endpoint:

![Diagnostic Report](assets/diagnostic_report.png)

---

## Future Work

- Extend to FD002-FD004 datasets (multiple operating conditions, multiple fault modes)
- LSTM / neural network models for sequential pattern recognition
- Agentic layer: LLM-orchestrated diagnostic assistant calling this system as a tool

---

## License

This project uses the [NASA CMAPSS dataset](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), publicly available for research and educational purposes.
