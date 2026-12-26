"""
Hourly End-to-End Pipeline Entrypoint (used by GitHub Actions hourly job)
Steps:
1. Fetches live weather & AQI data from OpenWeather (2.5 free), AQICN, and Open-Meteo (UV Index).
2. Fuses and imputes observations into one aligned record.
3. Appends to recent history, engineers features (lags, rolling means, cyclical time).
4. Uploads the latest feature row to Hopsworks Feature Store (graceful warning if unreachable).
5. Runs the LangGraph Multi-Agent Reasoning Layer (Forecast -> Alert -> Drift -> Weather Report).
6. Triggers automated retraining if the Drift Agent flags drift.
"""

import os
import sys
import pandas as pd
from datetime import datetime, timezone

from src.data_pipeline.fusion_imputation import fuse_current_observations, engineer_features
from src.features.feature_store import upload_to_feature_group
from src.agents.graph import run_agentweather_pipeline


def run_hourly_pipeline(trigger_retrain_on_drift: bool = False) -> int:
    now_utc = datetime.now(timezone.utc)
    is_daily_run = now_utc.hour == 0  # Daily report run at 00:00 UTC

    print("=" * 65)
    print(f"   AGENTWEATHER HOURLY PIPELINE | {now_utc.isoformat()}")
    print("=" * 65)

    # 1. Fetch & Fuse current observations
    fused = fuse_current_observations()
    print("[*] Fused current observation:", {k: v for k, v in fused.items() if k != "fused_at"})

    # 2. Combine with recent history to compute accurate lags & rolling features
    parquet_path = "data/historical_backfill.parquet"
    new_row_df = pd.DataFrame([fused])
    new_row_df["timestamp"] = pd.to_datetime(new_row_df["timestamp"], utc=True)

    if os.path.exists(parquet_path):
        history_df = pd.read_parquet(parquet_path)
        history_df["timestamp"] = pd.to_datetime(history_df["timestamp"], utc=True)
        # Keep only raw columns from tail to avoid stale engineered columns colliding
        raw_cols = [c for c in new_row_df.columns if c in history_df.columns and c != "fused_at"]
        combined_raw = pd.concat(
            [history_df[raw_cols].tail(72), new_row_df[raw_cols]],
            ignore_index=True
        ).drop_duplicates(subset=["timestamp"], keep="last")
        engineered_df = engineer_features(combined_raw)
    else:
        engineered_df = engineer_features(new_row_df)

    latest_features_df = engineered_df.tail(1).copy()
    latest_features_dict = latest_features_df.iloc[0].to_dict()

    # 3. Upload latest feature row to Hopsworks Online Feature Store
    try:
        upload_to_feature_group(latest_features_df)
    except Exception as e:
        print(f"[WARNING] Hopsworks upload skipped/failed: {e}")

    # 4. Run LangGraph Multi-Agent Pipeline
    final_state = run_agentweather_pipeline(latest_features_dict, is_daily_run=is_daily_run)

    # 5. Drift-triggered retraining check
    drift_detected = final_state.get("drift_data", {}).get("retrain_triggered", False)
    if drift_detected and trigger_retrain_on_drift:
        print("\n[!] Drift detected — launching automated retraining pipeline...")
        from src.models.train import run_training_pipeline
        run_training_pipeline()

    print("\n[✓] Hourly pipeline completed.")
    return 0


if __name__ == "__main__":
    trigger = "--retrain-on-drift" in sys.argv
    sys.exit(run_hourly_pipeline(trigger_retrain_on_drift=trigger))
