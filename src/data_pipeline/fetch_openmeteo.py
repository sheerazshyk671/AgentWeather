"""
Open-Meteo API Ingestion Module (100% Free & Open, No API Key Required)
Provides:
1. Hourly UV Index (Current and Forecast)
2. Historical Weather & Air Quality Archive for Backfilling Training Data
"""

import requests
import pandas as pd
from typing import Dict, Any, Optional
from datetime import datetime, timezone, timedelta
import logging

from src.config import OPENMETEO_FORECAST_URL, OPENMETEO_ARCHIVE_URL, LATITUDE, LONGITUDE, TIMEZONE

logger = logging.getLogger(__name__)

def fetch_current_openmeteo_uv() -> Dict[str, Any]:
    """Fetches the current hour's UV index and backup metrics from Open-Meteo."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "uv_index,temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
        "timezone": "UTC"
    }

    response = requests.get(OPENMETEO_FORECAST_URL, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    uv_indices = hourly.get("uv_index", [])
    temps = hourly.get("temperature_2m", [])
    humidities = hourly.get("relative_humidity_2m", [])
    precips = hourly.get("precipitation", [])
    wind_speeds = hourly.get("wind_speed_10m", [])
    wind_dirs = hourly.get("wind_direction_10m", [])

    # Find the current UTC hour index
    now_utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00")
    idx = 0
    if now_utc_str in times:
        idx = times.index(now_utc_str)

    current_timestamp = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    return {
        "timestamp": current_timestamp,
        "uv_index": float(uv_indices[idx]) if idx < len(uv_indices) and uv_indices[idx] is not None else 0.0,
        "backup_temp_c": float(temps[idx]) if idx < len(temps) else None,
        "backup_humidity": float(humidities[idx]) if idx < len(humidities) else None,
        "backup_precipitation_mm": float(precips[idx]) if idx < len(precips) else 0.0,
        "backup_wind_speed_kmh": float(wind_speeds[idx]) if idx < len(wind_speeds) else None,
        "backup_wind_direction_deg": float(wind_dirs[idx]) if idx < len(wind_dirs) else None,
        "source": "Open-Meteo"
    }

def fetch_historical_archive(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetches full historical hourly weather and UV data from Open-Meteo archive.
    Dates in 'YYYY-MM-DD' format.
    """
    logger.info(f"Fetching historical weather data for Karachi from {start_date} to {end_date}...")
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,wind_direction_10m,direct_normal_irradiance",
        "timezone": "UTC"
    }

    response = requests.get(OPENMETEO_ARCHIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    hourly = data.get("hourly", {})

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly.get("time", []), utc=True),
        "temperature_c": hourly.get("temperature_2m", []),
        "relative_humidity": hourly.get("relative_humidity_2m", []),
        "precipitation_mm": hourly.get("precipitation", []),
        "wind_speed_kmh": hourly.get("wind_speed_10m", []),
        "wind_direction_deg": hourly.get("wind_direction_10m", []),
    })

    # Direct solar irradiance proxy or UV calculation:
    # Open-Meteo historical archive direct_normal_irradiance is closely correlated with UV.
    # We can also fetch air quality history or model UV index = irradiance / 100 approx, capped at 12
    irradiance = hourly.get("direct_normal_irradiance", [0] * len(df))
    df["uv_index"] = [round(max(0.0, float(irr) / 85.0), 1) if irr is not None else 0.0 for irr in irradiance]

    return df

if __name__ == "__main__":
    import json
    res = fetch_current_openmeteo_uv()
    print("Open-Meteo Current UV Response:", json.dumps({k: str(v) for k, v in res.items()}, indent=2))
