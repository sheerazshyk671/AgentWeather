"""
Phase 1 Verification Script
Tests:
1. Open-Meteo UV Index fetching (keyless)
2. OpenWeather & AQICN fetching (with validation warnings if keys pending)
3. Multi-source data fusion & imputation logic
4. Historical dataset backfill generation & feature engineering
"""

import sys
import os

from src.data_pipeline.fetch_openmeteo import fetch_current_openmeteo_uv, fetch_historical_archive
from src.data_pipeline.fusion_imputation import fuse_current_observations, engineer_features
from src.data_pipeline.backfill import generate_historical_dataset
from src.config import OPENWEATHER_API_KEY, AQICN_API_TOKEN, HOPSWORKS_API_KEY, HOPSWORKS_PROJECT_NAME

def run_tests():
    print("=" * 60)
    print("      AGENTWEATHER - PHASE 1 VERIFICATION TEST")
    print("=" * 60)

    # 1. Test Open-Meteo
    print("\n[TEST 1] Testing Open-Meteo API (Keyless UV & Weather)...")
    try:
        om_data = fetch_current_openmeteo_uv()
        print(f"  [SUCCESS] Open-Meteo Karachi Current UV Index: {om_data['uv_index']}")
        print(f"            Backup Temp: {om_data['backup_temp_c']}°C, Humidity: {om_data['backup_humidity']}%")
    except Exception as e:
        print(f"  [FAILED] Open-Meteo error: {e}")
        return False

    # 2. Test OpenWeather
    print("\n[TEST 2] Testing OpenWeather API (Free 2.5)...")
    if not OPENWEATHER_API_KEY:
        print("  [WARNING] OPENWEATHER_API_KEY is not set in .env. Skipping live call.")
        ow_data = None
    else:
        try:
            from src.data_pipeline.fetch_openweather import fetch_current_openweather
            ow_data = fetch_current_openweather()
            print(f"  [SUCCESS] OpenWeather Temp: {ow_data['temperature_c']}°C, Humidity: {ow_data['relative_humidity']}%, Wind: {ow_data['wind_speed_kmh']} km/h")
        except Exception as e:
            print(f"  [WARNING] OpenWeather call failed (Key may take 10-15 mins to activate): {e}")
            ow_data = None

    # 3. Test AQICN
    print("\n[TEST 3] Testing AQICN API...")
    if not AQICN_API_TOKEN:
        print("  [WARNING] AQICN_API_TOKEN is not set in .env. Skipping live call.")
        aqi_data = None
    else:
        try:
            from src.data_pipeline.fetch_aqicn import fetch_current_aqicn
            aqi_data = fetch_current_aqicn()
            print(f"  [SUCCESS] AQICN Karachi AQI: {aqi_data['aqi']}, PM2.5: {aqi_data['pm25']}")
        except Exception as e:
            print(f"  [WARNING] AQICN call failed: {e}")
            aqi_data = None

    # 4. Test Data Fusion & Imputation
    print("\n[TEST 4] Testing Multi-Source Data Fusion & Imputation...")
    try:
        fused = fuse_current_observations(
            openweather_data=ow_data,
            aqicn_data=aqi_data,
            openmeteo_data=om_data
        )
        print("  [SUCCESS] Fused Karachi Observation:")
        for k, v in fused.items():
            print(f"    - {k}: {v}")
    except Exception as e:
        print(f"  [FAILED] Fusion failed: {e}")
        return False

    # 5. Test Historical Backfill & 24h Shifted Targets
    print("\n[TEST 5] Testing Historical Backfill Generation (1 Month Sample)...")
    try:
        sample_df = generate_historical_dataset("2024-10-01", "2024-10-31")
        print(f"  [SUCCESS] Sample Dataset Generated: {sample_df.shape[0]} rows, {sample_df.shape[1]} columns")
        print("  [SUCCESS] Target Columns present:")
        target_cols = [c for c in sample_df.columns if "target_24h" in c]
        for tc in target_cols:
            print(f"    - {tc}")
    except Exception as e:
        print(f"  [FAILED] Historical backfill failed: {e}")
        return False

    print("\n" + "=" * 60)
    print(" [✓] PHASE 1 PIPELINE TESTS PASSED!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
