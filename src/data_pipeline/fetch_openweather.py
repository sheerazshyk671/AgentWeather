"""
OpenWeatherMap API Ingestion Module (Free 2.5 API)
Fetches current weather for Karachi:
- Temperature (°C)
- Humidity (%)
- Wind speed (converted to km/h) & direction (degrees)
- Precipitation / Rain (mm)
"""

import requests
from typing import Dict, Any, Optional
from datetime import datetime, timezone
import logging

from src.config import OPENWEATHER_BASE_URL, OPENWEATHER_API_KEY, LATITUDE, LONGITUDE, CITY_NAME

logger = logging.getLogger(__name__)

def fetch_current_openweather(api_key: Optional[str] = None) -> Dict[str, Any]:
    key = api_key or OPENWEATHER_API_KEY
    if not key:
        raise ValueError("OpenWeather API key is not set. Please add OPENWEATHER_API_KEY to your .env file.")

    params = {
        "lat": LATITUDE,
        "lon": LONGITUDE,
        "appid": key,
        "units": "metric"  # Temperature in Celsius, wind in m/s
    }

    response = requests.get(OPENWEATHER_BASE_URL, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()

    # Extract required fields safely
    main = data.get("main", {})
    wind = data.get("wind", {})
    rain = data.get("rain", {})

    temp = main.get("temp")
    humidity = main.get("humidity")
    # Wind speed in m/s converted to km/h (multiply by 3.6)
    wind_speed_ms = wind.get("speed", 0.0)
    wind_speed_kmh = wind_speed_ms * 3.6 if wind_speed_ms is not None else None
    wind_deg = wind.get("deg")

    # Rain in past 1 hour (mm)
    precipitation_mm = rain.get("1h", 0.0) if rain else 0.0

    timestamp = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    return {
        "timestamp": timestamp,
        "temperature_c": float(temp) if temp is not None else None,
        "relative_humidity": float(humidity) if humidity is not None else None,
        "wind_speed_kmh": round(float(wind_speed_kmh), 2) if wind_speed_kmh is not None else None,
        "wind_direction_deg": float(wind_deg) if wind_deg is not None else None,
        "precipitation_mm": float(precipitation_mm) if precipitation_mm is not None else 0.0,
        "source": "OpenWeather"
    }

if __name__ == "__main__":
    import json
    res = fetch_current_openweather()
    print("OpenWeather Response:", json.dumps({k: str(v) for k, v in res.items()}, indent=2))
