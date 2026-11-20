"""
Historical Upload Script to Hopsworks Feature Store
Generates 1 year of Karachi historical data and pushes to Hopsworks.
"""

import sys
import pandas as pd
from datetime import datetime, timezone, timedelta

from src.data_pipeline.backfill import generate_historical_dataset
from src.features.feature_store import upload_to_feature_group
from src.config import FEATURE_GROUP_NAME, FEATURE_GROUP_VERSION

def run_upload():
    print("=" * 60)
    print("      UPLOADING HISTORICAL BACKFILL TO HOPSWORKS")
    print("=" * 60)

    # 1 Year of historical hourly data: ~8,760 records
    start_date = "2023-11-20"
    end_date = "2024-11-20"
    print(f"[*] Generating dataset for Karachi from {start_date} to {end_date}...")
    df = generate_historical_dataset(start_date, end_date)

    print(f"[*] Dataset shape: {df.shape}")
    print(f"[*] Pushing to Hopsworks Feature Group '{FEATURE_GROUP_NAME}' v{FEATURE_GROUP_VERSION}...")
    fg = upload_to_feature_group(df)
    print("\n[✓] FULL PHASE 1 COMPLETED SUCCESSFULLY!")
    print("You can view your features in your Hopsworks web dashboard now!")

if __name__ == "__main__":
    run_upload()
