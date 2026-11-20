"""
Alert Agent Node
Requirement:
"Fixed rules check the forecast for hazards in any of the six metrics.
If one triggers, the agent writes the alert for the general public, sensitive groups and outdoor workers.
The Alert and Weather Report agents can use any LLM, and should have proper fallbacks."
"""

import json
from typing import Dict, Any, List, Optional
import logging

from src.agents.llm_client import invoke_llm_with_fallback

logger = logging.getLogger(__name__)

# Fixed Rules for Karachi Meteorological & Air Quality Hazards
HAZARD_THRESHOLDS = {
    "aqi_unhealthy": 150.0,
    "aqi_very_unhealthy": 200.0,
    "aqi_hazardous": 300.0,
    "temp_heatwave": 38.0,
    "temp_cold_spell": 12.0,
    "rain_heavy": 15.0,  # mm
    "wind_gale": 40.0,   # km/h
    "uv_extreme": 8.0
}

def evaluate_hazard_rules(forecasts: Dict[str, float]) -> List[str]:
    """Evaluates deterministic rule-based checks on forecasts."""
    active_triggers = []

    aqi = forecasts.get("aqi", 0.0)
    temp = forecasts.get("temperature_c", 25.0)
    rain = forecasts.get("precipitation_mm", 0.0)
    wind = forecasts.get("wind_speed_kmh", 10.0)
    uv = forecasts.get("uv_index", 0.0)
    humidity = forecasts.get("relative_humidity", 50.0)

    if aqi >= HAZARD_THRESHOLDS["aqi_hazardous"]:
        active_triggers.append(f"HAZARDOUS AIR QUALITY (AQI: {aqi:.1f}): Emergency health warnings in effect.")
    elif aqi >= HAZARD_THRESHOLDS["aqi_very_unhealthy"]:
        active_triggers.append(f"VERY UNHEALTHY AIR QUALITY (AQI: {aqi:.1f}): Severe respiratory risk.")
    elif aqi >= HAZARD_THRESHOLDS["aqi_unhealthy"]:
        active_triggers.append(f"UNHEALTHY AIR QUALITY (AQI: {aqi:.1f}): Airborne PM2.5 elevated.")

    if temp >= HAZARD_THRESHOLDS["temp_heatwave"]:
        active_triggers.append(f"EXTREME HEAT / HEATWAVE (Temp: {temp:.1f}°C): High risk of heat exhaustion.")
    elif temp <= HAZARD_THRESHOLDS["temp_cold_spell"]:
        active_triggers.append(f"UNUSUAL COLD (Temp: {temp:.1f}°C): Winter cold spell.")

    if rain >= HAZARD_THRESHOLDS["rain_heavy"]:
        active_triggers.append(f"HEAVY RAINFALL / URBAN FLOOD RISK (Precipitation: {rain:.1f}mm): Risk of waterlogging.")

    if wind >= HAZARD_THRESHOLDS["wind_gale"]:
        active_triggers.append(f"HIGH WIND / GALE WARNING (Wind: {wind:.1f} km/h): Strong coastal gusts.")

    if uv >= HAZARD_THRESHOLDS["uv_extreme"]:
        active_triggers.append(f"EXTREME UV RADIATION (UV Index: {uv:.1f}): Sun protection required.")

    if temp >= 33.0 and humidity >= 70.0:
        active_triggers.append(f"DANGEROUS HEAT INDEX / SULTRY CONDITIONS (Temp: {temp:.1f}°C, Humidity: {humidity:.1f}%).")

    return active_triggers

def run_alert_agent(forecasts: Dict[str, float]) -> Dict[str, Any]:
    """
    Checks hazard rules. If triggered, generates structured multi-audience alerts using LLM with fallback.
    """
    print("\n[Alert Agent] Checking Karachi hazard rules against forecasts...")
    active_hazards = evaluate_hazard_rules(forecasts)

    if not active_hazards:
        print("[Alert Agent] No severe hazards detected. Standard conditions prevail.")
        return {
            "has_alerts": False,
            "hazards_detected": [],
            "general_public_alert": "Normal weather and air quality conditions expected for Karachi. No major hazards.",
            "sensitive_groups_alert": "Safe to enjoy normal outdoor activities.",
            "outdoor_workers_alert": "Standard precautions applicable."
        }

    print(f"[Alert Agent] {len(active_hazards)} HAZARDS DETECTED! Crafting targeted alerts...")

    prompt = f"""
Meteorological & AQI Hazard Warnings have triggered for Karachi based on next 24-hour forecast:
Active Hazard Conditions:
{chr(10).join(f'- {h}' for h in active_hazards)}

Current Forecast Summary:
- Temperature: {forecasts.get('temperature_c')}°C
- Air Quality Index (AQI): {forecasts.get('aqi')}
- Humidity: {forecasts.get('relative_humidity')}%
- Rain: {forecasts.get('precipitation_mm')} mm
- Wind Speed: {forecasts.get('wind_speed_kmh')} km/h
- UV Index: {forecasts.get('uv_index')}

Task: Write three distinct, actionable advisory warnings in concise, professional bullet points for:
1. GENERAL PUBLIC: Clear advice on daily commute, ventilation, masks, travel.
2. SENSITIVE GROUPS: Specific medical/respiratory guidance for asthma patients, children, elderly.
3. OUTDOOR WORKERS: Protective measures for delivery riders, traffic wardens, construction workers.

Format response clearly with headers:
### General Public
### Sensitive Groups
### Outdoor Workers
"""
    system_msg = "You are the Chief Disaster & Weather Alert Officer for the Karachi Metropolitan Area."

    alert_text = invoke_llm_with_fallback(
        prompt=prompt,
        system_message=system_msg,
        agent_name="AlertAgent"
    )

    return {
        "has_alerts": True,
        "hazards_detected": active_hazards,
        "alert_text": alert_text
    }
