"""
Drift Agent Node
Requirements:
"The Drift Agent should check for both Data drift (compares live features with training features)
 and Model drift (compares recent forecast error with the usual error from validation).
 Drift log: each drift event (time, metric, drift type, score, threshold, action taken).
 Runs the drift detection pipeline. Alerts the team and starts an extra training run when drift crosses a threshold."
"""

import json
import os
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from typing import Dict, Any, List, Tuple, Optional
import logging

from src.config import TARGET_METRICS
from src.features.feature_store import log_drift

logger = logging.getLogger(__name__)

DATA_DRIFT_KS_THRESHOLD = 0.25      # KS statistic threshold (distribution shift)
MODEL_DRIFT_RATIO_THRESHOLD = 1.35  # Recent error > 1.35x benchmark validation error

def check_data_drift(baseline_df: pd.DataFrame, recent_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Compares recent live features against baseline training features using Kolmogorov-Smirnov 2-sample test.
    """
    drift_events = []

    for metric in TARGET_METRICS:
        if metric in baseline_df.columns and metric in recent_df.columns:
            base_s = baseline_df[metric].dropna().values
            recent_s = recent_df[metric].dropna().values

            if len(base_s) < 30 or len(recent_s) < 10:
                continue

            ks_stat, p_val = ks_2samp(base_s, recent_s)

            if ks_stat >= DATA_DRIFT_KS_THRESHOLD:
                action = "Alert logged: Triggering automated retrain pipeline"
                drift_events.append({
                    "metric": metric,
                    "drift_type": "Data",
                    "score": round(float(ks_stat), 4),
                    "threshold": DATA_DRIFT_KS_THRESHOLD,
                    "p_value": round(float(p_val), 4),
                    "action_taken": action
                })
                log_drift(metric, "Data", float(ks_stat), DATA_DRIFT_KS_THRESHOLD, action)

    return drift_events

def check_model_drift(recent_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Compares recent model forecast error against registered validation benchmark error.
    """
    drift_events = []

    for metric in TARGET_METRICS:
        meta_file = f"models/registry/{metric}_metadata.json"
        if not os.path.exists(meta_file):
            continue

        with open(meta_file, "r") as f:
            meta = json.load(f)
            val_rmse = meta.get("metrics", {}).get("rmse", 1.0)

        target_col = f"target_24h_{metric}"
        if target_col in recent_df.columns and metric in recent_df.columns:
            valid = recent_df[[metric, target_col]].dropna().tail(48)
            if len(valid) < 12:
                continue

            recent_rmse = float(np.sqrt(np.mean((valid[target_col] - valid[metric]) ** 2)))
            error_ratio = recent_rmse / max(0.001, val_rmse)

            if error_ratio >= MODEL_DRIFT_RATIO_THRESHOLD:
                action = f"Model drift detected (error ratio {error_ratio:.2f}x): Scheduling re-training"
                drift_events.append({
                    "metric": metric,
                    "drift_type": "Model",
                    "score": round(error_ratio, 4),
                    "threshold": MODEL_DRIFT_RATIO_THRESHOLD,
                    "action_taken": action
                })
                log_drift(metric, "Model", round(error_ratio, 4), MODEL_DRIFT_RATIO_THRESHOLD, action)

    return drift_events

def run_drift_agent(recent_df: pd.DataFrame, baseline_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Executes full drift detection pipeline.
    """
    print("\n[Drift Agent] Checking for Data Drift & Model Drift in Karachi metrics...")

    if baseline_df is None:
        parquet_path = "data/historical_backfill.parquet"
        if os.path.exists(parquet_path):
            baseline_df = pd.read_parquet(parquet_path).head(4000)
        else:
            baseline_df = recent_df

    data_drift_events = check_data_drift(baseline_df, recent_df)
    model_drift_events = check_model_drift(recent_df)

    all_drifts = data_drift_events + model_drift_events
    retrain_triggered = len(all_drifts) > 0

    if retrain_triggered:
        print(f"[Drift Agent] ALERT: Detected {len(all_drifts)} drift occurrences. Automated retraining signaled!")
        for d in all_drifts:
            print(f"  - {d['drift_type']} Drift on {d['metric']}: Score={d['score']} (Threshold: {d['threshold']})")
    else:
        print("[Drift Agent] No significant drift detected. Distributions and model errors are within tolerances.")

    return {
        "drift_detected": retrain_triggered,
        "drift_events": all_drifts,
        "retrain_triggered": retrain_triggered
    }
