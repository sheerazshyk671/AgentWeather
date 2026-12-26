# AgentWeather — Agentic Multi-Metric Weather & AQI Forecasting System

10Pearls SHINE Internship (Cohort 10 — Data Science) capstone project for **Karachi, Pakistan**.

Forecasts **6 metrics 24 hours ahead** (AQI, Temperature, Precipitation, Humidity, UV Index, Wind Speed) using a 100% free-tier serverless stack, **Hopsworks Feature Store & Model Registry**, a **LangGraph multi-agent reasoning layer**, **GitHub Actions** automation, and a **Streamlit** dashboard.

---

## Architecture

```text
OpenWeather (2.5 Free) + AQICN + Open-Meteo (UV & History)
                          │
                          ▼
         Data Fusion, Imputation & Features
                          │
                          ▼
        Hopsworks Feature Store & Model Registry
           ▲                              │
           │                              ▼
  Training Pipeline            LangGraph Multi-Agent Layer
  (Baseline, SARIMAX,          (Forecast → Alert → Drift → Report)
   XGBoost, PyTorch LSTM)                 │
                                          ▼
                                 Streamlit Dashboard
```

## Quick Start

```bash
# 1. Activate Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Fill in OPENWEATHER_API_KEY, AQICN_API_TOKEN, HOPSWORKS_API_KEY,
# HOPSWORKS_PROJECT_NAME, GROQ_API_KEY, GEMINI_API_KEY

# 4. Run Phase 1 verification
python -m tests.verify_phase1

# 5. Run EDA & Model Training
python -m src.data_pipeline.eda
python -m src.models.train

# 6. Run Hourly Pipeline + LangGraph Agents
python -m src.hourly_run

# 7. Launch Streamlit Dashboard
streamlit run app/dashboard.py
```

## Automation (GitHub Actions)

- **Hourly pipeline:** `.github/workflows/hourly_pipeline.yml` (runs every hour at minute 5 UTC, dispatches training workflow on drift).
- **Daily / drift-triggered training:** `.github/workflows/daily_training.yml` (runs daily at 01:00 UTC or on drift trigger).

Add these **Repository Secrets** in GitHub Settings → Secrets and variables → Actions:
`OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT_NAME`, `GROQ_API_KEY`, `GEMINI_API_KEY`.

## Documentation

Full technical report (data sources, Open-Meteo UV note, imputation, model leaderboard, SHAP explainability, issues & fixes, agent performance): [reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md).
