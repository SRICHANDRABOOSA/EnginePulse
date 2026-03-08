# Industrial Systems Monitoring & Predictive Analytics Platform

An end-to-end data engineering and analytics pipeline for monitoring system health, detecting anomalies, and predicting failures in turbofan jet engines using NASA's CMAPSS sensor dataset.

---

## Why This Project?

Industrial systems, whether turbofan engines, wind turbines, or power plants, share a common challenge: **failures develop gradually, hidden inside noisy sensor data, and are nearly impossible to catch with simple threshold rules.**

I built this project to demonstrate a practical, production-oriented approach to solving that problem:

| Challenge | Approach |
|-----------|----------|
| High-dimensional sensor streams | Systematic feature engineering and dimensionality reduction |
| Gradual degradation patterns | Rolling statistics and trend indicators to capture drift |
| Predicting *when* failure occurs | Remaining Useful Life (RUL) regression, not just binary classification |
| Real-world interpretability | Lightweight ML models (Logistic Regression, Random Forest) over black-box deep learning |
| Operationalizing insights | Interactive Streamlit dashboard for monitoring and alerting |

**The goal is not just to build a model, it's to build a system an engineer would actually trust and use.**

---

## Why NASA CMAPSS Dataset?

The [NASA Commercial Modular Aero-Propulsion System Simulation (CMAPSS)](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6/about_data) dataset is the industry-standard benchmark for predictive maintenance research. I chose it for specific reasons:

- **Realistic complexity**: 21 sensors, 3 operational settings, multiple fault modes across 4 scenarios
- **Run-to-failure data**: engines are run until they fail, so we get complete degradation trajectories
- **Well-documented physics**: degradation mechanisms (HPC wear, fan degradation) map to real failure modes
- **Industry recognition**: widely used in academic papers and industry demos, easy to discuss with engineers
- **Scalable complexity**: 4 sub-datasets ranging from simple (single fault, single condition) to complex (multiple faults, 6 operating conditions)

### Dataset Overview

| Scenario | Engines (Train/Test) | Operating Conditions | Fault Modes | Complexity |
|----------|---------------------|----------------------|-------------|------------|
| FD001 | 100 / 100 | 1 (Sea Level) | 1 (HPC Degradation) | Baseline |
| FD002 | 260 / 259 | 6 | 1 (HPC Degradation) | Multi-condition |
| FD003 | 100 / 100 | 1 (Sea Level) | 2 (HPC + Fan) | Multi-fault |
| FD004 | 248 / 249 | 6 | 2 (HPC + Fan) | Full complexity |

Each row contains: `unit_id | time_cycles | 3 operational settings | 21 sensor readings`

**Current focus:** FD001 (simplest scenario) as the foundation, with plans to generalize across all 4.

---

## Project Architecture

```
industrial-systems-monitoring/
│
├── data/
│   ├── raw/                          # Immutable source data (NASA CMAPSS)
│   └── processed/                    # Cleaned, transformed, ready-to-model data
│
├── notebooks/                        # Exploratory analysis (narrative + visuals)
│   ├── 01_data_exploration.ipynb     # [DONE] System understanding & EDA
│   ├── 02_preprocessing.ipynb        # [IN PROGRESS] Cleaning & normalization
│   ├── 02_feature_engineering.ipynb  # [PLANNED] Rolling stats, trend features
│   ├── 03_anomaly_detection.ipynb    # [PLANNED] Isolation Forest, anomaly scoring
│   └── 04_failure_prediction.ipynb   # [PLANNED] RUL prediction models
│
├── src/                              # Production-ready Python modules
│   ├── data_loader.py                # Data ingestion and column mapping
│   ├── preprocessing.py              # Cleaning, normalization, RUL creation
│   ├── feature_engineering.py        # Temporal and domain features
│   ├── models.py                     # Model definitions and training
│   └── evaluation.py                 # Metrics, validation, reporting
│
├── dashboard/
│   └── app.py                        # Streamlit monitoring dashboard
│
├── requirements.txt                  # Pinned dependencies
└── README.md
```

**Design principle:** Notebooks for exploration and storytelling, `src/` modules for reusable production code. Every notebook finding gets refactored into a testable function.

---

## Detailed Project Plan

### Phase 1: Data Understanding & Exploration (COMPLETED)

**Objective:** Understand the physical system before touching any models.

**What was done:**
- Loaded and profiled all 4 FD scenarios (20,631 rows for FD001 alone)
- Identified 7 constant/zero-variance features (sensor_1, 5, 10, 16, 18, 19, op_setting_3) that carry no predictive signal
- Analyzed sensor correlations with time to identify degradation indicators
- Created the RUL (Remaining Useful Life) target variable: `RUL = max_cycles - current_cycle`
- Documented system behavior from an engineering perspective

**Key Findings:**

| Category | Sensors | Behavior |
|----------|---------|----------|
| Strong degradation signal | sensor_11 (r=0.63), sensor_4 (r=0.62), sensor_15 (r=0.59) | Increase with wear, likely temperature/pressure indicators |
| Inverse degradation signal | sensor_12 (r=-0.61), sensor_7 (r=-0.60) | Decrease with wear, likely efficiency/flow indicators |
| No signal (constant) | sensor_1, 5, 10, 16, 18, 19 | Zero variance, removed |
| Noisy but informative | sensor_2, 3, 8, 9, 13 | Require smoothing before use |

**Engine lifecycle insight:** FD001 engines last 128-362 cycles (avg ~206), with high variability. This reinforces the need for per-engine monitoring, not fleet-wide thresholds.

### Phase 2: Preprocessing Pipeline (IN PROGRESS)

**Objective:** Build a clean, reproducible data pipeline.

**Steps:**
1. Remove constant features (7 identified)
2. Create RUL target variable per engine
3. Normalize sensor values (MinMax scaling within operating conditions)
4. Handle operational regime differences (critical for FD002/FD004)
5. Train/test split by engine ID (not random, to avoid data leakage)
6. Save processed datasets for reproducibility

**Implementation:** Function skeletons with docstrings are defined in `src/preprocessing.py`, being implemented and validated against notebook experiments.

### Phase 3: Feature Engineering (PLANNED)

**Objective:** Extract meaningful temporal and domain features from raw sensor streams.

**Planned features:**
- **Rolling statistics** (mean, std, min, max) over configurable windows (5, 10, 20 cycles)
- **Trend indicators**: slope of sensor values over recent windows (is it getting worse?)
- **Rate of change**: acceleration of degradation
- **Cross-sensor ratios**: efficiency metrics (e.g., output pressure / input temperature)
- **Operating regime clustering**: normalize by operating condition before feature extraction

### Phase 4: Anomaly Detection (PLANNED)

**Objective:** Detect abnormal system behavior without labeled failure data.

**Approach:**
- **Isolation Forest**: unsupervised, handles high-dimensional data well
- Anomaly scoring per time step
- Visualization of anomaly onset relative to actual failure
- Comparison with simple statistical methods (z-score, moving average deviation)

### Phase 5: Failure Prediction (PLANNED)

**Objective:** Predict Remaining Useful Life (RUL) and failure probability.

**Models (in order of complexity):**
1. **Linear Regression**: baseline, fully interpretable
2. **Random Forest Regressor**: handles non-linear degradation patterns
3. **Gradient Boosting (XGBoost)**: only if performance gains justify the added complexity

**Evaluation metrics:**
- RMSE on RUL prediction
- Scoring function (asymmetric, because late predictions are more costly than early ones)
- Feature importance analysis (which sensors matter most?)

### Phase 6: Monitoring Dashboard (PLANNED)

**Objective:** Make results accessible to non-technical stakeholders.

**Streamlit dashboard features:**
- Real-time engine health indicators
- Sensor trend visualization with anomaly highlighting
- RUL prediction with confidence intervals
- Fleet-level overview (which engines need attention?)

---

## Technology Stack

| Category | Tools | Rationale |
|----------|-------|-----------|
| **Data Processing** | Pandas 2.2, NumPy 1.26 | Industry standard for tabular time-series data |
| **Machine Learning** | scikit-learn 1.4, PyOD 1.1 | Lightweight, interpretable models; PyOD for anomaly detection algorithms |
| **Scientific Computing** | SciPy 1.12 | Signal processing, statistical tests |
| **Visualization** | Matplotlib 3.8, Seaborn 0.13, Plotly 5.18 | Static plots for analysis, interactive plots for dashboard |
| **Dashboard** | Streamlit 1.30 | Rapid prototyping of monitoring UIs |
| **Environment** | Jupyter, ipykernel, python-dotenv | Reproducible analysis and configuration |
| **Version Control** | Git & GitHub | Meaningful commit history, branch-based development |

---

## Current Progress

| Phase | Status | Key Deliverables |
|-------|--------|-----------------|
| Data Exploration | **DONE** | EDA notebook, system understanding notes, RUL creation |
| Preprocessing | **IN PROGRESS** | Function skeletons in `src/`, notebook framework |
| Feature Engineering | PLANNED | - |
| Anomaly Detection | PLANNED | - |
| Failure Prediction | PLANNED | - |
| Dashboard | PLANNED | - |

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

# Launch Jupyter for exploration
jupyter notebook notebooks/
```

---

## Relevance to Industrial Forecasting & Energy Systems

While this project uses turbofan engine data, the methodology transfers directly to energy systems monitoring:

| This Project | Energy Systems Parallel |
|-------------|------------------------|
| Sensor degradation detection | Wind turbine component wear monitoring |
| Remaining Useful Life prediction | Predictive maintenance scheduling for generation assets |
| Multi-regime normalization | Accounting for varying wind/solar conditions |
| Anomaly detection on time-series | Grid anomaly and outage prediction |
| Feature engineering on sensor streams | Weather and production feature engineering for forecasting |
| Interpretable ML over black-box models | Explainable predictions for grid operators and asset managers |

**The core skill set (time-series data engineering, sensor signal processing, and building trustworthy predictive systems) is domain-agnostic.**

---

## License

This project uses the [NASA CMAPSS dataset](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6/about_data), which is publicly available for research and educational purposes.
