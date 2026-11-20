import os
from dotenv import load_dotenv

# Load local environment variables from .env
load_dotenv()

# City & Geolocation Settings
CITY_NAME = "Karachi"
CITY_COUNTRY = "PK"
LATITUDE = 24.8607
LONGITUDE = 67.0011
TIMEZONE = "Asia/Karachi"

# API Endpoints
OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
AQICN_BASE_URL = "https://api.waqi.info/feed"
OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# API Keys from Environment
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
AQICN_API_TOKEN = os.getenv("AQICN_API_TOKEN", "")
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME", "agentweather_sheeraz")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# 6 Core Target Metrics for AgentWeather
TARGET_METRICS = [
    "temperature_c",
    "relative_humidity",
    "precipitation_mm",
    "wind_speed_kmh",
    "uv_index",
    "aqi"
]

# Hopsworks Feature Group & View Settings
FEATURE_GROUP_NAME = "karachi_weather_aqi_hourly"
FEATURE_GROUP_VERSION = 1
