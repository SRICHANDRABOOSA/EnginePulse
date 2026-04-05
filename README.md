# Industrial Systems Monitoring & Predictive Analytics

An end-to-end ML pipeline for predicting Remaining Useful Life (RUL) of turbofan jet engines using NASA's CMAPSS sensor dataset. From raw sensor data to a tuned XGBoost model with SHAP explainability, MLflow experiment tracking, and an interactive Streamlit monitoring dashboard.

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

![MLflow experiment comparison — generalization gap is the headline result](assets/mlflow_experiment_comparison.png)

**Key findings:**
- **Domain knowledge > algorithms > features.** RUL clipping (a domain insight) gave 62% RMSE reduction. Changing algorithms gave ~2%.
- **XGBoost's real win is generalization.** RF memorized training data (gap 12.6). Tuned XGBoost generalizes consistently (gap 2.0) — far more trustworthy for production.
- **SHAP revealed what RMSE couldn't.** Rolling features showed only 1% RMSE improvement, but SHAP analysis showed XGBoost relies on them as 3 of its top 4 inputs. The model fundamentally restructured how it makes decisions.

---

## Why This Project?

Industrial systems share a common challenge: **failures develop gradually, hidden inside noisy sensor data.** Simple threshold rules miss them. This project demonstrates a practical approach:

| Challenge | Approach |
|-----------|----------|
| High-dimensional sensor streams | Feature engineering + dimensionality reduction |
| Gradual degradation patterns | Rolling statistics to capture drift |
| Predicting *when* failure occurs | RUL regression, not binary classification |
| Model trustworthiness | Overfitting gap analysis + SHAP explainability |
| Interpretability | SHAP summary plots — explain WHY, not just WHAT |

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
│   └── 06_final_model.ipynb         # XGBoost + GridSearchCV + SHAP analysis
│
├── src/                              # Production-ready Python modules
│   ├── data_loader.py                # Load raw data, assign column names
│   ├── preprocessing.py              # Clean, create RUL, clip, split by engine
│   ├── feature_engineering.py        # Rolling features, anomaly scoring, scaling
│   ├── models.py                     # Train, tune, save/load models
│   └── evaluation.py                 # Metrics, diagnostic plots, SHAP
│
├── dashboard/
│   └── app.py                        # Streamlit monitoring dashboard (3 pages)
│
├── assets/                           # Screenshots for README
├── models/                           # Saved trained models (.pkl)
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
- Split by engine ID (not random rows) to prevent data leakage
- Fit scaler on training data only, transform both sets

### Phase 3: Baseline Models
- Linear Regression: RMSE 53.50 (underfits, but establishes floor)
- Random Forest: RMSE 51.33 (non-linear, barely better)
- **RUL Clipping at 125:** RMSE 19.31 — domain insight that healthy engines (RUL > 125) are interchangeable. This single decision gave 62% improvement.

### Phase 4: Feature Engineering
- Rolling mean and std (window=5) for top 3 sensors
- Isolation Forest anomaly score trained on healthy engines (RUL > 100)
- RMSE improvement was marginal, but SHAP later revealed these features became the model's primary inputs

### Phase 5: Final Model
- XGBoost with GridSearchCV (54 combinations, 3-fold CV)
- Best params: `learning_rate=0.01, max_depth=5, n_estimators=300, subsample=0.8`
- **RMSE: 18.83, Gap: 2.0** — best accuracy AND generalization
- SHAP analysis: anomaly_score is #1 feature, rolling means are #2-4, raw sensors near zero impact

---

## Key Learnings

1. **Baseline first, always.** Without a baseline, you can't measure improvement. Without a scoreboard, you're guessing.

2. **Domain knowledge outperforms algorithm sophistication.** RUL clipping gave 62% improvement. Switching from RF to XGBoost gave ~2%.

3. **RMSE doesn't tell the whole story.** The train-test gap reveals trustworthiness. SHAP reveals decision logic. Both matter more than a single metric.

4. **Features that don't improve RMSE can still restructure the model.** Rolling features showed 1% RMSE gain but became 3 of XGBoost's top 4 inputs per SHAP.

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
| Version Control | Git, GitHub |

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/Dr-DKP/industrial-systems-monitoring.git
cd industrial-systems-monitoring

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order (01 → 07)
jupyter notebook notebooks/

# Run the Streamlit dashboard
streamlit run dashboard/app.py
```

---

## Future Work

- FastAPI prediction endpoint for serving RUL predictions as a REST API
- Extend to FD002-FD004 datasets (multiple operating conditions, multiple fault modes)
- LSTM / neural network models for sequential pattern recognition

---

## License

This project uses the [NASA CMAPSS dataset](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6/about_data), publicly available for research and educational purposes.