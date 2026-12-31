"""
AgentWeather — Karachi 24-Hour Weather & AQI Forecasting Dashboard
Built with Streamlit & Plotly.

Sections:
1. Overview & 24h Forecast Cards (all 6 metrics) + News-Style Weather Report
2. Agent Activity Panel (Active Hazard Alerts & Triggered Rules)
3. Model Performance Leaderboard (RMSE, MAE, R² vs Naive Baseline)
4. EDA & SHAP Explainability (Diurnal Patterns, Correlation Matrix, Feature Importance)
5. Drift Monitoring & Agent Call / Failure Logs
"""

import json
import os
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="AgentWeather | Karachi 24h Forecast",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Paths ----------
LATEST_STATE_PATH = "data/ledger/latest_agent_state.json"
FORECAST_LEDGER_PATH = "data/ledger/forecast_ledger.parquet"
AGENT_LOG_PATH = "data/ledger/agent_call_log.parquet"
DRIFT_LOG_PATH = "data/ledger/drift_log.parquet"
LEADERBOARD_PATH = "data/metrics/leaderboard.json"
EDA_PATH = "data/eda/eda_summary.json"
SHAP_PATH = "data/explainability/shap_summary.json"

METRIC_LABELS = {
    "temperature_c": ("Temperature", "°C", "🌡️"),
    "relative_humidity": ("Humidity", "%", "💧"),
    "precipitation_mm": ("Precipitation", "mm", "🌧️"),
    "wind_speed_kmh": ("Wind Speed", "km/h", "💨"),
    "uv_index": ("UV Index", "", "☀️"),
    "aqi": ("Air Quality (AQI)", "", "🌫️"),
}


# ---------- Helpers ----------
def load_json(path: str):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def load_parquet(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_parquet(path)
    return pd.DataFrame()


def aqi_badge(aqi: float):
    if aqi <= 50:
        return "Good", "#16a34a"
    if aqi <= 100:
        return "Moderate", "#ca8a04"
    if aqi <= 150:
        return "Unhealthy for Sensitive Groups", "#ea580c"
    if aqi <= 200:
        return "Unhealthy", "#dc2626"
    if aqi <= 300:
        return "Very Unhealthy", "#9333ea"
    return "Hazardous", "#7f1d1d"


def uv_badge(uv: float):
    if uv <= 2:
        return "Low"
    if uv <= 5:
        return "Moderate"
    if uv <= 7:
        return "High"
    if uv <= 10:
        return "Very High"
    return "Extreme"


# ---------- Load Data ----------
state = load_json(LATEST_STATE_PATH) or {}
leaderboard_raw = load_json(LEADERBOARD_PATH) or []
eda = load_json(EDA_PATH) or {}
shap_data = load_json(SHAP_PATH) or {}
forecast_ledger = load_parquet(FORECAST_LEDGER_PATH)
agent_log = load_parquet(AGENT_LOG_PATH)
drift_log = load_parquet(DRIFT_LOG_PATH)

forecasts = state.get("forecasts", {})
alerts_data = state.get("alerts_data", {})
weather_report = state.get("weather_report", "")
drift_data = state.get("drift_data", {})
last_updated = state.get("timestamp", "N/A")

# ---------- Sidebar ----------
with st.sidebar:
    st.title("🌤️ AgentWeather")
    st.caption("Agentic Multi-Metric Weather & AQI Forecasting System")
    st.markdown("**City:** Karachi, Pakistan (`24.86°N, 67.00°E`)")
    st.markdown("**Timezone:** `Asia/Karachi (UTC+5)`")
    st.markdown(f"**Last Agent Run:** `{last_updated[:19].replace('T', ' ')} UTC`" if last_updated != "N/A" else "**Last Agent Run:** N/A")

    st.divider()
    st.subheader("Data Sources (100% Free)")
    st.markdown(
        "- **OpenWeather (2.5 Free):** Temp, Humidity, Wind, Rain\n"
        "- **AQICN:** Air Quality Index (AQI), PM2.5\n"
        "- **Open-Meteo:** UV Index & Historical Archive\n"
        "- **Hopsworks:** Feature Store & Model Registry"
    )

    st.divider()
    st.subheader("LLM Failover Stack")
    st.markdown(
        "- **Primary:** Groq (`qwen/qwen3.8-27b`)\n"
        "- **Fallback:** Google Gemini (`gemini-1.5-flash`)"
    )

    st.divider()
    if st.button("🔄 Refresh Live Pipeline", width="stretch"):
        with st.spinner("Running live ingestion & LangGraph agents..."):
            try:
                from src.hourly_run import run_hourly_pipeline
                run_hourly_pipeline(trigger_retrain_on_drift=False)
                st.success("Pipeline completed! Reloading view...")
                st.rerun()
            except Exception as e:
                st.error(f"Live run failed: {e}")

# ---------- Header ----------
st.markdown(
    """
    <div style="padding: 1rem 1.25rem; border-radius: 10px;
                background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%);
                color: white; margin-bottom: 1rem;">
        <h2 style="margin:0; color:white;">Karachi 24-Hour Weather & Air Quality Report</h2>
        <p style="margin:0.25rem 0 0 0; opacity:0.9;">
            Powered by Hopsworks Feature Store, Multi-Family ML Forecasting &amp; LangGraph Reasoning Agents
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Navigation Tabs ----------
tab_report, tab_agents, tab_models, tab_eda, tab_monitoring = st.tabs([
    "📰 Weather Report & Forecast",
    "🚨 Agent Activity & Alerts",
    "📊 Model Leaderboard",
    "🔍 EDA & SHAP Explainability",
    "📈 Drift & LLM Logs",
])

# ---------- TAB 1: Weather Report & 24h Forecasts ----------
with tab_report:
    st.subheader("24-Hour Ahead Forecast — All Six Metrics")

    metric_items = list(METRIC_LABELS.items())
    for row_start in range(0, len(metric_items), 3):
        cols = st.columns(3)
        for col, (key, (label, unit, icon)) in zip(cols, metric_items[row_start:row_start + 3]):
            val = forecasts.get(key)
            if val is not None:
                unit_sep = " " if unit in ("mm", "km/h") else ""
                display_val = f"{val}{unit_sep}{unit}"
            else:
                display_val = "N/A"
            delta_text = None
            if key == "aqi" and val is not None:
                cat, _ = aqi_badge(float(val))
                delta_text = cat
            elif key == "uv_index" and val is not None:
                delta_text = uv_badge(float(val))

            with col:
                st.metric(label=f"{icon} {label}", value=display_val, delta=delta_text)

    if forecasts.get("aqi") is not None:
        aqi_val = float(forecasts["aqi"])
        cat, color = aqi_badge(aqi_val)
        st.markdown(
            f"<div style='padding:0.6rem 1rem; border-left:5px solid {color}; "
            f"background-color:rgba(0,0,0,0.03); border-radius:4px; margin-top:0.5rem;'>"
            f"<strong>AQI Status:</strong> {aqi_val:.0f} — <span style='color:{color}; font-weight:700;'>{cat}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("📺 Evening Broadcast: News-Style Weather Report")
    if weather_report:
        st.markdown(weather_report)
    else:
        st.info("No weather report generated yet. Run the hourly pipeline or click 'Refresh Live Pipeline' in the sidebar.")

    if not forecast_ledger.empty:
        st.divider()
        st.subheader("Recent Forecast Ledger Entries")
        st.dataframe(forecast_ledger.tail(18).sort_index(ascending=False), width="stretch", hide_index=True)

# ---------- TAB 2: Agent Activity & Alerts ----------
with tab_agents:
    st.subheader("🤖 LangGraph Multi-Agent Activity Panel")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast Agent", "Active", f"{len(forecasts)} metrics")
    c2.metric("Alert Agent", "ALERT" if alerts_data.get("has_alerts") else "Clear", f"{len(alerts_data.get('hazards_detected', []))} hazard(s)")
    c3.metric("Drift Agent", "DRIFT" if drift_data.get("drift_detected") else "Stable", f"{len(drift_data.get('drift_events', []))} event(s)")
    c4.metric("Weather Report Agent", "Generated" if weather_report else "Pending", "Daily / On Alert")

    st.divider()
    st.subheader("🚨 Hazard Alerts & Targeted Advisories")
    if alerts_data.get("has_alerts"):
        for hazard in alerts_data.get("hazards_detected", []):
            st.error(f"**TRIGGERED:** {hazard}")

        if alerts_data.get("alert_text"):
            st.markdown(alerts_data["alert_text"])
        else:
            st.warning("Hazard detected, but no detailed LLM advisory text was recorded.")
    else:
        st.success("No severe weather or AQI hazards triggered for the next 24 hours.")
        st.markdown(f"- **General Public:** {alerts_data.get('general_public_alert', 'Normal conditions.')}")
        st.markdown(f"- **Sensitive Groups:** {alerts_data.get('sensitive_groups_alert', 'Safe for normal activity.')}")
        st.markdown(f"- **Outdoor Workers:** {alerts_data.get('outdoor_workers_alert', 'Standard precautions.')}")

# ---------- TAB 3: Model Leaderboard ----------
with tab_models:
    st.subheader("📊 Multi-Family Model Evaluation Leaderboard")
    st.caption("Time-based split comparing Naive Baseline (24h persistence), Statistical (SARIMAX), Classical ML (XGBoost), and Deep Learning (LSTM).")

    if leaderboard_raw:
        lb_df = pd.DataFrame(leaderboard_raw)
        selected_metric = st.selectbox(
            "Filter by Metric (or view all)",
            options=["All Metrics"] + sorted(lb_df["metric"].unique().tolist()),
        )

        view_df = lb_df if selected_metric == "All Metrics" else lb_df[lb_df["metric"] == selected_metric]
        st.dataframe(view_df, width="stretch", hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_rmse = px.bar(
                view_df,
                x="metric" if selected_metric == "All Metrics" else "model_name",
                y="rmse",
                color="model_family",
                barmode="group",
                title="Validation RMSE (Lower is Better)",
            )
            st.plotly_chart(fig_rmse, width="stretch")

        with col_b:
            fig_mae = px.bar(
                view_df,
                x="metric" if selected_metric == "All Metrics" else "model_name",
                y="mae",
                color="model_family",
                barmode="group",
                title="Validation MAE (Lower is Better)",
            )
            st.plotly_chart(fig_mae, width="stretch")
    else:
        st.info("Leaderboard not found. Run `python -m src.models.train` to generate evaluation results.")

# ---------- TAB 4: EDA & SHAP ----------
with tab_eda:
    st.subheader("🔍 Exploratory Data Analysis (EDA)")
    if eda:
        st.caption(f"Total historical observations analyzed: **{eda.get('total_observations', 0):,}**")

        stats = eda.get("summary_statistics", {})
        if stats:
            stats_df = pd.DataFrame(stats).T.reset_index().rename(columns={"index": "metric"})
            st.markdown("**Descriptive Summary Statistics**")
            st.dataframe(stats_df, width="stretch", hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            diurnal = eda.get("diurnal_patterns", {})
            if diurnal:
                d_df = pd.DataFrame(diurnal).T.reset_index().rename(columns={"index": "hour"})
                d_df["hour"] = d_df["hour"].astype(int)
                d_df = d_df.sort_values("hour")
                metric_choice = st.selectbox("Select metric for 24h diurnal cycle", options=list(METRIC_LABELS.keys()), key="diurnal_metric")
                if metric_choice in d_df.columns:
                    fig_d = px.line(
                        d_df,
                        x="hour",
                        y=metric_choice,
                        markers=True,
                        title=f"Average Diurnal Pattern: {METRIC_LABELS[metric_choice][0]} (Local Time)",
                    )
                    st.plotly_chart(fig_d, width="stretch")

        with col2:
            corr = eda.get("correlation_matrix", {})
            if corr:
                corr_df = pd.DataFrame(corr)
                fig_c = px.imshow(
                    corr_df,
                    text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Cross-Metric Correlation Heatmap",
                )
                st.plotly_chart(fig_c, width="stretch")
    else:
        st.info("EDA summary not found. Run `python -m src.data_pipeline.eda`.")

    st.divider()
    st.subheader("🧠 SHAP Explainability — Top Predictive Features")
    if shap_data:
        shap_metric = st.selectbox("Select metric to inspect SHAP feature importances", options=list(shap_data.keys()), key="shap_metric")
        entry = shap_data[shap_metric]
        st.markdown(f"**Summary:** {entry.get('explanation_summary', '')}")
        top_feats = entry.get("top_features", {})
        if top_feats:
            sf_df = pd.DataFrame(
                [{"feature": k, "mean_abs_shap": v} for k, v in top_feats.items()]
            ).sort_values("mean_abs_shap", ascending=True)
            fig_s = px.bar(
                sf_df,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                title=f"Top {len(sf_df)} Predictors for {shap_metric} (Mean |SHAP Value|)",
            )
            st.plotly_chart(fig_s, width="stretch")
    else:
        st.info("SHAP summary not found. Run `python -m src.models.train`.")

# ---------- TAB 5: Drift & LLM Call Logs ----------
with tab_monitoring:
    st.subheader("📉 Data & Model Drift Events")
    if not drift_log.empty:
        st.dataframe(drift_log.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
        fig_drift = px.bar(
            drift_log,
            x="metric",
            y="score",
            color="drift_type",
            title="Detected Drift Scores vs Thresholds",
        )
        st.plotly_chart(fig_drift, width="stretch")
    else:
        st.success("No drift events logged yet.")

    st.divider()
    st.subheader("🧾 Agent LLM Call Log & Failure Log")
    if not agent_log.empty:
        total_calls = len(agent_log)
        failed_df = agent_log[agent_log["status"].str.contains("FAILED", na=False)]
        avg_latency = float(agent_log["latency_ms"].mean()) if "latency_ms" in agent_log.columns else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Total LLM Calls", total_calls)
        m2.metric("Failed / Fallback Calls", len(failed_df))
        m3.metric("Avg Latency", f"{avg_latency:.1f} ms")

        st.markdown("**All LLM Calls**")
        st.dataframe(agent_log.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)

        st.markdown("**Failure Log**")
        if not failed_df.empty:
            st.dataframe(failed_df.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
        else:
            st.success("Zero LLM call failures recorded! Primary Groq provider is healthy.")
    else:
        st.info("No LLM calls logged yet.")
