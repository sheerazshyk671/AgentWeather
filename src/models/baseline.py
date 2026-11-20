"""
Naive Baseline Benchmark Model
Requirement: "Compare all models with a naive baseline (the value from 24 hours ago) and report scores for each metric."
The naive forecast for t + 24 is simply observation(t).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from src.config import TARGET_METRICS

def evaluate_naive_baseline(df_test: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Computes RMSE, MAE, and R² for naive persistence baseline on the test split.
    Predicted target(t + 24) = current observation(t).
    """
    results = {}

    for metric in TARGET_METRICS:
        target_col = f"target_24h_{metric}"
        if target_col not in df_test.columns or metric not in df_test.columns:
            continue

        valid = df_test[[metric, target_col]].dropna()
        if len(valid) == 0:
            continue

        y_true = valid[target_col].values
        # Naive forecast is the current value
        y_pred = valid[metric].values

        rmse = float(root_mean_squared_error(y_true, y_pred))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        results[metric] = {
            "model_family": "Naive Baseline",
            "model_name": "Persistence (24h lag)",
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4)
        }

    return results

if __name__ == "__main__":
    df = pd.read_parquet("data/historical_backfill.parquet")
    test_split = df.tail(len(df) // 5)  # 20% test split
    res = evaluate_naive_baseline(test_split)
    for m, scores in res.items():
        print(f"{m:20} -> RMSE: {scores['rmse']:8.2f} | MAE: {scores['mae']:8.2f} | R²: {scores['r2']:8.2f}")
