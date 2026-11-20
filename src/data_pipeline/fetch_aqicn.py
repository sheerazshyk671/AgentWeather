"""
AQICN (Air Quality Open Data Platform) API Ingestion Module
Fetches current air quality & pollutant data for Karachi:
- Air Quality Index (AQI)
- PM2.5, PM10, NO2, SO2, O3, CO
"""

import requests
from typing import Dict, Any, Optional
from datetime import datetime, timezone
import logging

from src.config import AQICN_BASE_URL, AQICN_API_TOKEN, LATITUDE, LONGITUDE

logger = logging.getLogger(__name__)

def fetch_current_aqicn(api_token: Optional[str] = None) -> Dict[str, Any]:
    token = api_token or AQICN_API_TOKEN
    if not token:
        raise ValueError("AQICN API token is not set. Please add AQICN_API_TOKEN to your .env file.")

    # WAQI geo query: /feed/geo:{lat};{lng}/?token={token}
    url = f"{AQICN_BASE_URL}/geo:{LATITUDE};{LONGITUDE}/"
    params = {"token": token}

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    res_json = response.json()

    if res_json.get("status") != "ok":
        raise ValueError(f"AQICN API returned error: {res_json.get('data')}")

    data = res_json.get("data", {})
    aqi = data.get("aqi")
    iaqi = data.get("iaqi", {})

    pm25 = iaqi.get("pm25", {}).get("v")
    pm10 = iaqi.get("pm10", {}).get("v")
    no2 = iaqi.get("no2", {}).get("v")
    so2 = iaqi.get("so2", {}).get("v")
    o3 = iaqi.get("o3", {}).get("v")
    co = iaqi.get("co", {}).get("v")

    timestamp = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    return {
        "timestamp": timestamp,
        "aqi": float(aqi) if aqi is not None and aqi != "-" else None,
        "pm25": float(pm25) if pm25 is not None else None,
        "pm10": float(pm10) if pm10 is not None else None,
        "no2": float(no2) if no2 is not None else None,
        "so2": float(so2) if so2 is not None else None,
        "o3": float(o3) if o3 is not None else None,
        "co": float(co) if co is not None else None,
        "source": "AQICN"
    }

if __name__ == "__main__":
    import json
    res = fetch_current_aqicn()
    print("AQICN Response:", json.dumps({k: str(v) for k, v in res.items()}, indent=2))
