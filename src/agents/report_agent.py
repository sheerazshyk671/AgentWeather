"""
Weather Report Agent Node
Requirement:
"Writes one news-style report from the forecasts and alerts.
Runs daily and after a new alert."
"""

from typing import Dict, Any, Optional
import logging

from src.agents.llm_client import invoke_llm_with_fallback

logger = logging.getLogger(__name__)

def run_weather_report_agent(forecasts: Dict[str, float], alerts_data: Optional[Dict[str, Any]] = None) -> str:
    """
    Synthesizes forecasts and alerts into an engaging, news-anchor style weather broadcast report.
    """
    print("\n[Weather Report Agent] Synthesizing news-style weather bulletin...")

    alerts_summary = "None"
    if alerts_data and alerts_data.get("has_alerts"):
        hazards = alerts_data.get("hazards_detected", [])
        alerts_summary = "; ".join(hazards)

    prompt = f"""
Generate an engaging, professional, broadcast-ready news-style weather report for Karachi, Pakistan.

24-Hour Forecast Data:
- Expected Temperature: {forecasts.get('temperature_c', 'N/A')}°C
- Air Quality Index (AQI): {forecasts.get('aqi', 'N/A')}
- Humidity: {forecasts.get('relative_humidity', 'N/A')}%
- Expected Precipitation: {forecasts.get('precipitation_mm', 0.0)} mm
- Wind Conditions: {forecasts.get('wind_speed_kmh', 'N/A')} km/h
- Maximum UV Index: {forecasts.get('uv_index', 'N/A')}
- Active Alerts: {alerts_summary}

Structure the news report with:
1. HEADLINE: Punchy, catchy news broadcast headline for Karachi.
2. MORNING TO EVENING OUTLOOK: The diurnal progression (sea breeze, heat, evening coolness).
3. AIR QUALITY & HEALTH FOCUS: Discussion on Karachi smog/AQI and coastal atmospheric conditions.
4. KEY TAKEAWAY FOR CITIZENS: One actionable closing advice.

Tone: Professional news anchor (e.g. Dawn News / BBC Style), authoritative, empathetic, concise.
"""
    system_msg = "You are the Senior Chief Meteorologist and Anchor for the Karachi Evening Weather Bulletin."

    report_text = invoke_llm_with_fallback(
        prompt=prompt,
        system_message=system_msg,
        agent_name="WeatherReportAgent"
    )

    print("[Weather Report Agent] News report generated successfully.")
    return report_text
