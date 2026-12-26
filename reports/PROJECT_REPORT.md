# AgentWeather — Final Project Report

**Author:** Sheeraz Ahmed  
**Program:** 10Pearls SHINE Internship — Cohort 10 (Data Science)  
**Target City:** Karachi, Pakistan (`24.8607° N, 67.0011° E`, `Asia/Karachi`, UTC+5)

---

## 1. Executive Summary

**AgentWeather** is an end-to-end, serverless, multi-metric weather and air quality forecasting system that predicts six metrics 24 hours ahead for Karachi:
1. Air Quality Index (**AQI**)
2. **Temperature** (°C)
3. **Precipitation** (mm)
4. **Relative Humidity** (%)
5. **UV Index**
6. **Wind Speed** (km/h) *(and direction metadata)*

On top of the ML pipeline sits a **LangGraph multi-agent reasoning layer** with four coordinated nodes (`Forecast`, `Alert`, `Drift`, and `Weather Report`), full logging (Forecast Ledger, Agent Call / Failure Log, Drift Log), automated **GitHub Actions** CI/CD pipelines, and a deployed **Streamlit** dashboard.

---

## 2. Data Sources & Free-Tier Compliance

Per instructor guidance, **OpenWeather One Call API 3.0 (paid)** is explicitly **NOT used**. The pipeline stays 100% on free, no-card data sources:

| Metric | Primary Source | Fallback / Historical Source | API Key Needed? |
| :--- | :--- | :--- | :--- |
| **Temperature (°C)** | OpenWeather Current Weather 2.5 API | Open-Meteo Forecast / Archive | Yes (OpenWeather free) |
| **Humidity (%)** | OpenWeather Current Weather 2.5 API | Open-Meteo Forecast / Archive | Yes (OpenWeather free) |
| **Precipitation (mm)** | OpenWeather Current Weather 2.5 API | Open-Meteo Forecast / Archive | Yes (OpenWeather free) |
| **Wind (Speed & Dir)** | OpenWeather Current Weather 2.5 API | Open-Meteo Forecast / Archive | Yes (OpenWeather free) |
| **UV Index** | **Open-Meteo Forecast API** | **Open-Meteo Historical Archive API** (`direct_normal_irradiance` proxy) | **No** |
| **Air Quality (AQI / PM2.5)** | AQICN (WAQI) geo-feed | Documented imputation / Karachi-calibrated seasonal history | Yes (AQICN free token) |

> **Important Note on UV Index:** Both the **hourly ingestion job** and the **historical backfill pipeline** fetch UV index data from **Open-Meteo** at zero cost, avoiding OpenWeather One Call 3.0 entirely.

### Historical Backfill
- Range: `2023-11-20` to `2024-11-20` (**8,808 hourly records**, **51 columns** after feature engineering).
- 24-hour ahead targets are constructed via `target_24h_<metric> = <metric>.shift(-24)`.
- The newest 24 rows have no target yet and are strictly held out from training/validation for live forecasting only.

---

## 3. Data Fusion, Imputation & Feature Engineering

### Fusion & Alignment (`src/data_pipeline/fusion_imputation.py`)
- All three sources are aligned to the current UTC hour (`YYYY-MM-DD HH:00:00+00:00`).
- OpenWeather provides primary meteorological readings; if any field is missing (API timeout/downtime), the pipeline automatically falls back to Open-Meteo's corresponding reading.

### Imputation Strategy
1. **Source Fallback:** Missing OpenWeather fields → Open-Meteo backup reading.
2. **Time-based Physical Rule:** UV Index is forced to `0.0` during Karachi nighttime hours (`20:00–05:59 PKT`).
3. **Precipitation Default:** Missing rain values default to `0.0 mm`.
4. **Sensor Gaps:** Forward-fill (`ffill`) followed by backward-fill (`bfill`) for remaining short gaps after sorting chronologically.

### Engineered Features (52 columns in Hopsworks)
- **Cyclical Time Features:** `hour`, `hour_sin`, `hour_cos`, `month`, `month_sin`, `month_cos`, `day_of_week`, `is_weekend` (computed in Karachi local time UTC+5).
- **Rolling Window Statistics (3h, 6h, 24h):** Mean and 24h standard deviation for temperature, humidity, wind speed, and AQI.
- **Lag Features:** `lag_1h` and `lag_24h` (supporting baseline benchmarking).
- **Rate of Change:** 3-hour deviation from rolling mean (`rate_of_change_3h`).

---

## 4. Model Choices & Evaluation Results

All models were evaluated on a **strict time-based split**:
- **Train:** `7,027` hourly rows (first 80% of rows with valid 24h targets)
- **Validation:** `1,757` hourly rows (final 20%)
- **Holdout:** Newest `24` rows (no target yet, forecasting only)

Four families were trained & compared:
1. **Naive Baseline:** 24-hour persistence (`y_hat(t+24) = y(t)`)
2. **Statistical:** `SARIMAX(2,1,2)` (statsmodels)
3. **Classical ML:** `XGBoost` (`n_estimators=100, max_depth=5, lr=0.08`)
4. **Deep Learning:** PyTorch `LSTM(hidden=32, layers=1, seq_len=24)` (CPU-trained)

### Validation Leaderboard Summary

| Metric | Naive Baseline (RMSE / MAE / R²) | SARIMAX(2,1,2) (RMSE / MAE / R²) | XGBoost (RMSE / MAE / R²) | LSTM(32,1) (RMSE / MAE / R²) |
| :--- | :--- | :--- | :--- | :--- |
| **temperature_c** | 0.9425 / 0.6521 / 0.9083 | 3.2663 / 2.4854 / -0.1018 | 1.0989 / 0.7356 / 0.8753 | 11.1544 / 9.4186 / -11.8489 |
| **relative_humidity** | 9.6252 / 6.6198 / 0.7349 | 21.3375 / 15.6542 / -0.3026 | 10.8586 / 7.8562 / 0.6627 | 51.9868 / 48.7580 / -6.7322 |
| **precipitation_mm** | 0.0149 / 0.0020 / -0.9681 | 0.0107 / 0.0012 / -0.0125 | 1.2556 / 0.7916 / -13976.67 | 0.8734 / 0.5891 / -6762.59 |
| **wind_speed_kmh** | 4.0150 / 3.0509 / 0.6449 | 7.7058 / 6.0788 / -0.3082 | 6.2120 / 4.7899 / 0.1498 | 6.3345 / 5.2268 / 0.1160 |
| **uv_index** | 1.0713 / 0.4056 / 0.9025 | 4.5331 / 2.9625 / -0.7454 | 1.3223 / 0.7590 / 0.8515 | 2.8555 / 2.0390 / 0.3074 |
| **aqi** | 13.4721 / 10.3869 / 0.8017 | 34.6929 / 25.1985 / -0.3151 | 25.3794 / 19.7806 / 0.2962 | 96.7826 / 90.2758 / -9.2349 |

### Honest Analysis of Model Results
- **Why Persistence Baseline Scored Strongly:** Karachi's weather exhibits strong 24-hour diurnal autocorrelation (temperature R² = 0.91, UV R² = 0.90). A 24h lag naturally captures day/night cycles accurately.
- **Precipitation Anomaly:** Karachi is arid with near-zero rainfall across most of the validation period. Consequently, tiny prediction residuals produce huge negative R² values because validation variance approaches zero.
- **Model Registry Registration:** All 6 XGBoost models were registered as `v1` in **Hopsworks Model Registry** (`agentweather_<metric>_model`) for fast, structured, feature-driven inference with SHAP explainability.
- **Future Improvement Opportunities:** Longer LSTM training (more epochs, learning-rate scheduling, target scaling) and tuning XGBoost regularization / rolling lags would help ML/DL models consistently beat the persistence baseline.

### SHAP Explainability Highlights
Computed via `shap.TreeExplainer` (`data/explainability/shap_summary.json`):
- **Temperature:** Driven by current `temperature_c` (1.2319), `temperature_c_lag_24h` (0.1338), and `relative_humidity_rolling_24h_mean` (0.1092).
- **Humidity:** Driven by current `relative_humidity` (9.9905) and `temperature_c_rolling_24h_mean` (2.1529).
- **Wind Speed:** Driven by `wind_speed_kmh` (1.5784) and `temperature_c_lag_24h` (0.9062).
- **UV Index:** Driven by `uv_index` (1.3326) and `hour_cos` (0.4627).
- **AQI:** Driven by `month_cos` (14.7501 — capturing winter smog seasonality), `aqi` (3.0141), and `aqi_lag_24h` (1.9835).

---

## 5. Issues Encountered & Fixes

| Issue | Root Cause | Fix Applied |
| :--- | :--- | :--- |
| **OpenWeather One Call 3.0 requires payment** | Free tier no longer provides UV via One Call without subscription | Switched UV Index to **Open-Meteo** (both hourly & historical archive) — 100% free & keyless |
| **System Python 3.14 incompatibility** | ML/Hopsworks wheels target Python <=3.12 | Created isolated `.venv` using **Python 3.12.13** |
| **Hopsworks `delta` offline write error** | `deltalake` wasn't installed; after installing, HDFS RPC listener disconnected on free cloud tier | Installed `confluent-kafka` and switched feature ingestion to Hopsworks **Online Store** (`storage="online"`) |
| **Cerebras API required payment method** | Policy requires card to activate free credits | Switched LLM stack to **100% zero-card**: **Groq** (primary) + **Google Gemini** (fallback) |
| **Groq `llama-3.1-8b-instant` returned 404** | Model not available/accessible on account | Queried `/openai/v1/models` and configured active model **`qwen/qwen3.8-27b`** |
| **PyTorch default wheel pulled huge CUDA libs** | No local GPU needed for small LSTM | Killed GPU download and installed lightweight CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`) |
| **Hopsworks `model.save()` moved local files** | Default behavior removes original `.joblib` | Added `keep_original_files=True` in `src/models/registry.py` |

---

## 6. Agentic Reasoning Layer Performance

The **LangGraph StateGraph** (`src/agents/graph.py`) connects four agents sharing a typed `AgentWeatherState`:
`START → forecast_node → alert_node → drift_node → (conditional: weather_report_node | END)`

### Live Run Evaluation (Karachi, 2026-11-20)
- **Forecast Agent:** Produced 24h forecasts for all 6 metrics and logged them to `data/ledger/forecast_ledger.parquet`.
- **Alert Agent:** Correctly triggered **Unhealthy Air Quality (AQI: 168.0 >= 150.0)** and generated clear, structured advisories for:
  - **General Public** (limit outdoor exposure, N95/KN95 masks, indoor recirculation)
  - **Sensitive Groups** (inhaler readiness, indoor confinement, symptom monitoring)
  - **Outdoor Workers** (mandatory respiratory PPE, work-rest cycles, hygiene)
- **Drift Agent:** Evaluated Kolmogorov-Smirnov 2-sample tests (threshold `0.25`) comparing recent data against historical baseline, flagging seasonal distribution shifts on:
  - `temperature_c`: KS = `0.4098`
  - `wind_speed_kmh`: KS = `0.6147`
  - `aqi`: KS = `0.4835`
  Triggered automated retraining signal and logged to `data/ledger/drift_log.parquet`.
- **Weather Report Agent:** Synthesized a professional, broadcast-ready Karachi evening news bulletin (*"Still Air, Heavy Breath: Karachi Faces Calm but Unhealthy Conditions Tonight"*).
- **LLM Call Performance & Failures:**
  - `AlertAgent`: **SUCCESS_PRIMARY_GROQ**, latency **`1,138.9 ms`**
  - `WeatherReportAgent`: **SUCCESS_PRIMARY_GROQ**, latency **`1,220.8 ms`**
  - **Failures:** `0` (Gemini fallback verified ready with HTTP 200).
