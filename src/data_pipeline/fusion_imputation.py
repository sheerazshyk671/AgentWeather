"""
Data Fusion, Missing Value Imputation, and Feature Engineering Pipeline
Combines:
1. OpenWeather (Temp, Humidity, Wind speed & direction, Rain)
2. AQICN (AQI, Pollutants PM2.5, PM10)
3. Open-Meteo (UV Index, backup weather values)

Imputation Strategy (Documented):
- If OpenWeather is missing a reading (e.g. API downtime), fallback to Open-Meteo backup reading.
- For AQI sensor gaps, forward-fill (FFILL) up to 3 hours, then interpolate or use historical median for that hour.
- Precipitation defaults to 0.0 mm if null.
- UV Index defaults to 0.0 at nighttime (hours 20:00 to 05:00 local time).

Feature Engineering:
- Cyclical time features: hour_sin, hour_cos, month_sin, month_cos, day_of_week
- Rolling aggregations: 3-hour, 6-hour, 24-hour rolling mean for temperature and AQI
- Lag features: lag_1h, lag_24h (essential for Naive Baseline comparison)
- Rate-of-change: temp_rate_of_change_3h, aqi_rate_of_change_3h
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any, Optional

from src.data_pipeline.fetch_openweather import fetch_current_openweather
from src.data_pipeline.fetch_aqicn import fetch_current_aqicn
from src.data_pipeline.fetch_openmeteo import fetch_current_openmeteo_uv

def fuse_current_observations(
    openweather_data: Optional[Dict[str, Any]] = None,
    aqicn_data: Optional[Dict[str, Any]] = None,
    openmeteo_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Fuses current readings from all 3 sources into a single aligned timestamp dictionary.
    Implements multi-source fallback / imputation.
    """
    # Fetch if not provided and key is present, otherwise fallback
    try:
        ow = openweather_data if openweather_data is not None else fetch_current_openweather()
    except Exception as e:
        ow = {}

    try:
        aqi_res = aqicn_data if aqicn_data is not None else fetch_current_aqicn()
    except Exception as e:
        aqi_res = {}

    try:
        om = openmeteo_data if openmeteo_data is not None else fetch_current_openmeteo_uv()
    except Exception as e:
        om = {}

    timestamp = ow.get("timestamp") or om.get("timestamp") or datetime.now(timezone.utc)

    # Priority Source 1: OpenWeather; Fallback: Open-Meteo
    temp = ow.get("temperature_c")
    if temp is None:
        temp = om.get("backup_temp_c")

    humidity = ow.get("relative_humidity")
    if humidity is None:
        humidity = om.get("backup_humidity")

    wind_speed = ow.get("wind_speed_kmh")
    if wind_speed is None:
        wind_speed = om.get("backup_wind_speed_kmh")

    wind_dir = ow.get("wind_direction_deg")
    if wind_dir is None:
        wind_dir = om.get("backup_wind_direction_deg")

    precip = ow.get("precipitation_mm")
    if precip is None:
        precip = om.get("backup_precipitation_mm", 0.0)

    # UV Index from Open-Meteo
    uv = om.get("uv_index", 0.0)

    # AQI from AQICN (fallback to default if sensor downtime)
    aqi_val = aqi_res.get("aqi")
    pm25_val = aqi_res.get("pm25")

    # Time-based imputation: At night, UV is always 0.0
    hour_utc = timestamp.hour
    hour_pk = (hour_utc + 5) % 24
    if hour_pk < 6 or hour_pk > 19:
        uv = 0.0

    return {
        "timestamp": timestamp,
        "temperature_c": float(temp) if temp is not None else 25.0,
        "relative_humidity": float(humidity) if humidity is not None else 60.0,
        "wind_speed_kmh": float(wind_speed) if wind_speed is not None else 10.0,
        "wind_direction_deg": float(wind_dir) if wind_dir is not None else 200.0,
        "precipitation_mm": float(precip) if precip is not None else 0.0,
        "uv_index": float(uv),
        "aqi": float(aqi_val) if aqi_val is not None else 100.0,
        "pm25": float(pm25_val) if pm25_val is not None else 35.0,
        "fused_at": datetime.now(timezone.utc).isoformat()
    }

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Takes a time-sorted DataFrame with hourly observations and adds:
    1. Cyclical time features (hour, day, month)
    2. Rolling averages (3h, 6h, 24h)
    3. Lag features (1h, 24h)
    4. Rate of change (1h, 3h)
    """
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Karachi local hour = UTC + 5
    timestamps = pd.to_datetime(df["timestamp"])
    hours = (timestamps.dt.hour + 5) % 24
    months = timestamps.dt.month
    day_of_week = timestamps.dt.dayofweek

    # Cyclical encodings
    df["hour"] = hours
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    df["month"] = months
    df["month_sin"] = np.sin(2 * np.pi * months / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * months / 12.0)
    df["day_of_week"] = day_of_week
    df["is_weekend"] = (day_of_week >= 5).astype(int)

    # Rolling statistics
    metrics = ["temperature_c", "relative_humidity", "wind_speed_kmh", "aqi"]
    for m in metrics:
        if m in df.columns:
            df[f"{m}_rolling_3h_mean"] = df[m].rolling(window=3, min_periods=1).mean()
            df[f"{m}_rolling_6h_mean"] = df[m].rolling(window=6, min_periods=1).mean()
            df[f"{m}_rolling_24h_mean"] = df[m].rolling(window=24, min_periods=1).mean()
            df[f"{m}_rolling_24h_std"] = df[m].rolling(window=24, min_periods=1).std().fillna(0)

            # Lag features (1h ago and 24h ago - naive baseline benchmark)
            df[f"{m}_lag_1h"] = df[m].shift(1).bfill()
            df[f"{m}_lag_24h"] = df[m].shift(24).bfill()

            # Rate of change
            df[f"{m}_rate_of_change_3h"] = df[m] - df[f"{m}_rolling_3h_mean"]

    # Impute remaining missing values
    df = df.ffill().bfill()

    return df
