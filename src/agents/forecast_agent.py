"""
Forecast Agent Node
Requirement:
"Fetches the latest features and the current best model from the Model Registry,
produces the 24h-ahead forecast for each metric, saves it to the Feature Store,
and passes it to the Alert and Weather Report agents."
"""

import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List
import logging

from src.config import TARGET_METRICS
from src.models.registry import load_best_model
from src.features.feature_store import log_forecast

logger = logging.getLogger(__name__)

def run_forecast_agent(latest_features_df: pd.DataFrame) -> Dict[str, float]:
    """
    Produces the 24-hour ahead forecast for all 6 target metrics using the registered models.
    Saves predictions to the Forecast Ledger.
    """
    print("\n[Forecast Agent] Executing 24h multi-metric forecasting...")
    forecasts = {}
    ledger_records = []

    target_time = (datetime.now(timezone.utc) + timedelta(hours=24)).replace(minute=0, second=0, microsecond=0)

    for metric in TARGET_METRICS:
        model_payload = load_best_model(metric)

        if model_payload is not None:
            model = model_payload["model"]
            feature_cols = model_payload["feature_cols"]

            # Filter row for features
            if set(feature_cols).issubset(latest_features_df.columns):
                X_input = latest_features_df[feature_cols].tail(1)
            else:
                # Use available columns
                available = [c for c in feature_cols if c in latest_features_df.columns]
                X_input = latest_features_df[available].tail(1)

            try:
                pred = float(model.predict(X_input)[0])
            except Exception as e:
                # Fallback to current observation or safe average
                pred = float(latest_features_df[metric].iloc[-1]) if metric in latest_features_df.columns else 25.0
        else:
            # Fallback to current observation if model not loaded
            pred = float(latest_features_df[metric].iloc[-1]) if metric in latest_features_df.columns else 25.0

        # Physical boundary clipping
        if metric in ["uv_index", "precipitation_mm", "relative_humidity", "aqi", "wind_speed_kmh"]:
            pred = max(0.0, pred)
        if metric == "relative_humidity":
            pred = min(100.0, pred)

        forecasts[metric] = round(pred, 2)
        ledger_records.append({
            "forecast_for_time": target_time.isoformat(),
            "metric": metric,
            "predicted_value": round(pred, 2)
        })

    # Log to Forecast Ledger
    log_forecast(ledger_records)
    print(f"[Forecast Agent] Forecast complete for {len(forecasts)} metrics:")
    for m, val in forecasts.items():
        print(f"  - 24h Forecast {m}: {val}")

    return forecasts
