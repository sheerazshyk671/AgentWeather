"""
Hopsworks Feature Store & Logging Interface
Manages:
1. Hourly weather & AQI Feature Group (Online & Offline)
2. Forecast Ledger (Logs every 24h forecast produced)
3. Agent Call Log (LLM prompts, latency, status, failures)
4. Drift Log (Data and Model drift metrics, triggers)
"""

import os
import hopsworks
import pandas as pd
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List
import logging

from src.config import (
    HOPSWORKS_API_KEY,
    HOPSWORKS_PROJECT_NAME,
    FEATURE_GROUP_NAME,
    FEATURE_GROUP_VERSION,
    CITY_NAME
)

logger = logging.getLogger(__name__)

def get_feature_store():
    """Authenticates and connects to the Hopsworks Project Feature Store."""
    if not HOPSWORKS_API_KEY:
        raise ValueError("HOPSWORKS_API_KEY is not set in environment or .env file.")

    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME
    )
    return project.get_feature_store()

def upload_to_feature_group(df: pd.DataFrame, feature_group_name: str = FEATURE_GROUP_NAME, version: int = FEATURE_GROUP_VERSION):
    """
    Creates or updates the Hopsworks Feature Group with processed features & observations.
    Uses online storage for instantaneous availability across agents and dashboard.
    """
    fs = get_feature_store()

    upload_df = df.copy()
    upload_df["city"] = CITY_NAME

    # Convert timestamp to int millisecond for Hopsworks event_time
    if pd.api.types.is_datetime64_any_dtype(upload_df["timestamp"]):
        upload_df["timestamp"] = upload_df["timestamp"].astype("int64") // 10**6

    print(f"[*] Connecting to feature group '{feature_group_name}' v{version}...")
    fg = fs.get_or_create_feature_group(
        name=feature_group_name,
        version=version,
        description="Hourly Karachi Weather and AQI Observations, Features, and 24h Targets",
        primary_key=["city", "timestamp"],
        event_time="timestamp",
        online_enabled=True
    )

    print(f"[*] Inserting {len(upload_df)} records into Hopsworks online store...")
    fg.insert(upload_df, storage="online")
    print(f"[+] Successfully uploaded features to Hopsworks Feature Group: {feature_group_name}")
    return fg

def log_forecast(forecasts: List[Dict[str, Any]]):
    """
    Logs produced forecasts to the Forecast Ledger.
    Format: list of dicts with keys: ['forecast_time', 'metric', 'predicted_value']
    """
    df = pd.DataFrame(forecasts)
    df["city"] = CITY_NAME
    df["created_at"] = int(datetime.now(timezone.utc).timestamp() * 1000)

    # Local ledger cache for fast dashboard access
    os.makedirs("data/ledger", exist_ok=True)
    ledger_file = "data/ledger/forecast_ledger.parquet"
    if os.path.exists(ledger_file):
        existing = pd.read_parquet(ledger_file)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_parquet(ledger_file, index=False)
    print(f"[+] Logged {len(forecasts)} forecasts to Forecast Ledger.")

def log_agent_call(agent_name: str, prompt: str, response: str, latency_ms: float, status: str, error: Optional[str] = None):
    """
    Logs agent LLM execution metrics to Agent Call Log.
    Failed calls form the failure log.
    """
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_name": agent_name,
        "prompt_snippet": prompt[:200],
        "response_snippet": response[:200] if response else "",
        "latency_ms": round(latency_ms, 2),
        "status": status,
        "error": error or ""
    }

    os.makedirs("data/ledger", exist_ok=True)
    call_log_file = "data/ledger/agent_call_log.parquet"
    new_df = pd.DataFrame([log_entry])
    if os.path.exists(call_log_file):
        existing = pd.read_parquet(call_log_file)
        new_df = pd.concat([existing, new_df], ignore_index=True)
    new_df.to_parquet(call_log_file, index=False)
    print(f"[+] Agent call logged for '{agent_name}' (Status: {status}, Latency: {latency_ms:.1f}ms)")

def log_drift(metric: str, drift_type: str, score: float, threshold: float, action_taken: str):
    """
    Logs drift detection events to Drift Log.
    """
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metric": metric,
        "drift_type": drift_type,  # 'Data' or 'Model'
        "score": round(score, 4),
        "threshold": round(threshold, 4),
        "action_taken": action_taken
    }

    os.makedirs("data/ledger", exist_ok=True)
    drift_log_file = "data/ledger/drift_log.parquet"
    new_df = pd.DataFrame([entry])
    if os.path.exists(drift_log_file):
        existing = pd.read_parquet(drift_log_file)
        new_df = pd.concat([existing, new_df], ignore_index=True)
    new_df.to_parquet(drift_log_file, index=False)
    print(f"[+] Drift logged for {metric} ({drift_type} drift: score={score:.4f}, threshold={threshold:.4f})")
