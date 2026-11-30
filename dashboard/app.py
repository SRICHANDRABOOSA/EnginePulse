import sys
sys.path.append('src')   # adds src/ to path so data_loader, preprocessing etc. are importable

import streamlit as st
import pandas as pd
import numpy as np
import shap
import joblib
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from data_loader import load_dataset, load_rul_targets
from preprocessing import remove_constant_features, create_rul_target
from feature_engineering import create_rolling_features, create_anomaly_scores, scale_features
from report_generator import generate_report

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EnginePulse: Predictive Maintenance & Engine Health Monitoring",
    page_icon="🔧",
    layout="wide",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Subtle light grey page background */
    .stApp { background-color: #f5f7fa; }

    /* Sidebar styling */
    [data-testid="stSidebar"] { background-color: #1a1f2e; }

    /* White text for labels, markdown, radio, captions in sidebar */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] small { color: #e0e6f0 !important; }

    /* Selectbox stays with default dark text on white background */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: white !important;
    }

    /* Metric card styling */
    [data-testid="metric-container"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }

    /* Page title */
    h1 { color: #1a1f2e; font-weight: 700; }
    h2, h3 { color: #2d3748; }
</style>
""", unsafe_allow_html=True)


# ── Cached data loading ────────────────────────────────────────────────────────
@st.cache_data
def load_all_data():
    df_train = load_dataset('data/raw/train_FD001.txt')
    df_test  = load_dataset('data/raw/test_FD001.txt')
    df_rul   = load_rul_targets('data/raw/RUL_FD001.txt')
    return df_train, df_test, df_rul


@st.cache_data
def build_test_features(df_train_raw, df_test_raw):
    df_train = remove_constant_features(df_train_raw)
    df_train = create_rul_target(df_train)
    df_train = create_rolling_features(df_train)
    df_train, iso_forest = create_anomaly_scores(df_train, sensor_cols=None)

    df_test = remove_constant_features(df_test_raw)
    df_test = create_rolling_features(df_test)
    sensor_cols = [c for c in df_test.columns if c.startswith('sensor_')]
    df_test['anomaly_score'] = iso_forest.decision_function(df_test[sensor_cols])

    df_train = df_train.dropna()
    df_test  = df_test.dropna()
    df_train, df_test, scaler = scale_features(df_train, df_test)
    return df_train, df_test


@st.cache_resource
def load_model():
    return joblib.load('models/xgboost_rul_predictor.pkl')


# ── Boot ───────────────────────────────────────────────────────────────────────
df_train_raw, df_test_raw, df_rul = load_all_data()
df_train_processed, df_test_processed = build_test_features(df_train_raw, df_test_raw)
model = load_model()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## EnginePulse")
st.sidebar.caption("Predictive Maintenance & Engine Health Monitoring")
st.sidebar.markdown("<small>NASA CMAPSS FD001</small>", unsafe_allow_html=True)
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", ["Engine Health", "RUL Prediction", "SHAP Explainability"])

engine_ids = sorted(df_test_processed['unit_number'].unique().astype(int))
selected_engine = st.sidebar.selectbox("Select engine", engine_ids)

# ── Filter + predict (runs on every engine change) ────────────────────────────
engine_train_raw      = df_train_raw[df_train_raw['unit_number'] == selected_engine]
engine_test_processed = df_test_processed[df_test_processed['unit_number'] == selected_engine]

drop_cols    = ['unit_number', 'time_cycle']
feature_cols = [c for c in engine_test_processed.columns if c not in drop_cols + ['RUL']]
X_engine     = engine_test_processed[feature_cols]
predictions  = model.predict(X_engine)
predicted_rul = float(predictions[-1])
actual_rul    = float(df_rul.loc[int(selected_engine)])  # type: ignore
error         = abs(predicted_rul - actual_rul)

# ── Sidebar status badge ───────────────────────────────────────────────────────
if predicted_rul > 50:
    status_color, status_text, icon = "#16a34a", "HEALTHY", "✅"
elif predicted_rul > 20:
    status_color, status_text, icon = "#d97706", "MAINTENANCE SOON", "⚠️"
else:
    status_color, status_text, icon = "#dc2626", "CRITICAL RISK", "🚨"

st.sidebar.markdown(f"""
<div style="
    background: {status_color};
    color: white;
    padding: 16px;
    border-radius: 10px;
    text-align: center;
    font-weight: 700;
    font-size: 1em;
    margin-top: 8px;
">
    {icon} {status_text}<br>
    <span style="font-weight: 400; font-size: 0.85em;">Est. {predicted_rul:.0f} cycles remaining</span>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Predicted RUL:** {predicted_rul:.0f} cycles")
st.sidebar.markdown(f"**Actual RUL:** {actual_rul:.0f} cycles")
st.sidebar.markdown(f"**Error:** {error:.0f} cycles")

# ── CHART DEFAULTS ─────────────────────────────────────────────────────────────
CHART_DEFAULTS = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="#fafbfc",
    font=dict(family="Inter, sans-serif", size=12, color="#2d3748"),
    margin=dict(l=20, r=20, t=50, b=30),
)

# ── Page 1: Engine Health ──────────────────────────────────────────────────────
if page == "Engine Health":
    st.title(f"Engine {selected_engine}: Sensor Health")
    st.caption("Raw sensor readings with 10-cycle rolling trend. Degradation shows as drift in the final cycles.")

    top_sensors = ['sensor_11', 'sensor_9', 'sensor_4']
    colors      = ['#4f46e5', '#e11d48', '#059669']
    # labels      = ['Sensor 11', 'Sensor 9', 'Sensor 4']

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        #subplot_titles=labels,
    )

    for i, sensor in enumerate(top_sensors):
        x       = engine_train_raw['time_cycle']
        y_raw   = engine_train_raw[sensor]
        y_trend = y_raw.rolling(window=10).mean()

        fig.add_trace(go.Scatter(
            x=x, y=y_raw,
            line=dict(color=colors[i], width=1),
            opacity=0.2,
            showlegend=False,
        ), row=i+1, col=1)

        fig.add_trace(go.Scatter(
            x=x, y=y_trend,
            line=dict(color=colors[i], width=2.5),
            name=sensor.replace('_', ' ').title(),
            showlegend=True,
        ), row=i+1, col=1)

        fig.update_yaxes(
            showgrid=True,
            gridcolor='#e2e8f0',
            gridwidth=1,
            row=i+1, col=1
        )

    fig.update_xaxes(title_text="Operating Time (Cycles)", row=3, col=1, showgrid=True, gridcolor='#e2e8f0')
    fig.update_layout(height=720, legend=dict(orientation="h", y=-0.08), **CHART_DEFAULTS)
    st.plotly_chart(fig, use_container_width=True)

    # Anomaly score
    st.subheader("Anomaly Score Over Time")
    st.caption("Isolation Forest score: drops below 0 as the engine degrades.")

    if 'anomaly_score' in engine_test_processed.columns:
        fig2 = go.Figure()

        # Danger zone shading below 0
        fig2.add_hrect(y0=-1, y1=0, fillcolor="#fee2e2", opacity=0.4, line_width=0)

        fig2.add_trace(go.Scatter(
            x=engine_test_processed['time_cycle'],
            y=engine_test_processed['anomaly_score'],
            line=dict(color='#e11d48', width=2),
            fill='tonexty',
            name='Anomaly Score',
        ))
        fig2.add_hline(y=0, line_dash="dash", line_color="#dc2626", line_width=1.5,
                       annotation_text="Anomaly threshold", annotation_position="top right")
        fig2.update_layout(
            height=280,
            xaxis_title="Time Cycle",
            yaxis_title="Score",
            showlegend=False,
            **CHART_DEFAULTS
        )
        st.plotly_chart(fig2, use_container_width=True)


# ── Page 2: RUL Prediction ────────────────────────────────────────────────────
elif page == "RUL Prediction":
    st.title(f"Engine {selected_engine}: Remaining Useful Life")
    st.caption("XGBoost prediction vs ground truth from NASA RUL answer key.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted RUL", f"{predicted_rul:.0f} cycles",
                delta=f"{predicted_rul - actual_rul:+.1f} vs actual", delta_color="inverse")
    col2.metric("Actual RUL", f"{actual_rul:.0f} cycles")
    col3.metric("Absolute Error", f"{error:.0f} cycles")

    st.subheader("RUL Projection")

    fig3 = go.Figure()

    # Danger zone: below 30 cycles
    fig3.add_hrect(y0=0, y1=30, fillcolor="#fee2e2", opacity=0.3, line_width=0,
                   annotation_text="Critical zone", annotation_position="top left")

    # Prediction curve with fill
    fig3.add_trace(go.Scatter(
        x=engine_test_processed['time_cycle'],
        y=predictions,
        mode='lines',
        name='Predicted RUL',
        line=dict(color='#4f46e5', width=3),
        fill='tozeroy',
        fillcolor='rgba(79, 70, 229, 0.08)',
    ))

    # Actual RUL line
    fig3.add_hline(
        y=actual_rul,
        line_dash="dot",
        line_color="#e11d48",
        line_width=2,
        annotation_text=f"Actual RUL: {actual_rul:.0f}",
        annotation_position="top right",
        annotation_font_color="#e11d48",
    )

    fig3.update_layout(
        height=420,
        xaxis_title="Time Cycle",
        yaxis_title="Remaining Useful Life (cycles)",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.1),
        **CHART_DEFAULTS
    )
    st.plotly_chart(fig3, use_container_width=True)


# ── Page 3: SHAP Explainability ───────────────────────────────────────────────
elif page == "SHAP Explainability":
    st.title(f"Engine {selected_engine}: Why this prediction?")
    st.caption("SHAP values for the most recent sensor reading. Green pushes RUL higher. Red pulls it lower.")

    X_last = X_engine.iloc[[-1]]

    with st.spinner("Computing SHAP values..."):
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_last)

    shap_df = pd.DataFrame({
        'Feature': feature_cols,
        'SHAP Value': shap_values[0],
    }).sort_values('SHAP Value')

    shap_df['Color'] = ['#e11d48' if v < 0 else '#059669' for v in shap_df['SHAP Value']]

    fig4 = go.Figure(go.Bar(
        x=shap_df['SHAP Value'],
        y=shap_df['Feature'],
        orientation='h',
        marker_color=shap_df['Color'],
        hovertemplate="<b>%{y}</b><br>Impact: %{x:+.2f} cycles<extra></extra>",
    ))

    fig4.add_vline(x=0, line_width=1.5, line_color="#94a3b8")

    fig4.update_layout(
        height=650,
        xaxis_title="Impact on predicted RUL (cycles)",
        yaxis_title=None,
        **CHART_DEFAULTS
    )
    st.plotly_chart(fig4, use_container_width=True)

    top_pos = shap_df[shap_df['SHAP Value'] > 0].tail(1)['Feature'].values
    top_neg = shap_df[shap_df['SHAP Value'] < 0].head(1)['Feature'].values

    if len(top_pos):
        st.success(f"Biggest positive driver: **{top_pos[0]}**: this reading suggests the engine is in good condition.")
    if len(top_neg):
        st.error(f"Biggest negative driver: **{top_neg[0]}**: this reading is the main indicator of degradation.")

    # ── PDF Diagnostic Report ─────────────────────────────────────────────────
    st.divider()
    st.subheader("Diagnostic Report")

    # Map dashboard status label back to the key generate_report expects
    if predicted_rul > 50:
        report_status = "healthy"
    elif predicted_rul > 20:
        report_status = "warning"
    else:
        report_status = "critical"

    anomaly_score_val = float(engine_test_processed['anomaly_score'].iloc[-1])

    pdf_bytes = generate_report(
        engine_id=int(selected_engine),
        predicted_rul=predicted_rul,
        actual_rul=actual_rul,
        anomaly_score=anomaly_score_val,
        shap_df=shap_df,
        status=report_status,
    )

    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name=f"engine_{selected_engine}_diagnostic_report.pdf",
        mime="application/pdf",
    )
