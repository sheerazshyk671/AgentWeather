"""
Exploratory Data Analysis (EDA) Module
Requirement: "Perform thorough EDA on each metric before modelling."
Computes:
1. Descriptive summary statistics (mean, std, min, median, max, skewness)
2. Diurnal patterns (24-hour cycle trends per metric)
3. Cross-metric correlation matrix (Weather vs AQI)
4. Saves data to data/eda/ for Streamlit Dashboard display
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, Any

from src.config import TARGET_METRICS

def run_eda(df: pd.DataFrame) -> Dict[str, Any]:
    os.makedirs("data/eda", exist_ok=True)

    summary_stats = {}
    for metric in TARGET_METRICS:
        if metric in df.columns:
            s = df[metric].dropna()
            summary_stats[metric] = {
                "count": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "25%": round(float(s.quantile(0.25)), 2),
                "50% (median)": round(float(s.median()), 2),
                "75%": round(float(s.quantile(0.75)), 2),
                "max": round(float(s.max()), 2),
                "skewness": round(float(s.skew()), 2)
            }

    # Diurnal (Hourly) Trends
    diurnal_stats = {}
    if "hour" in df.columns:
        grouped = df.groupby("hour")[TARGET_METRICS].mean().round(2)
        diurnal_stats = grouped.to_dict(orient="index")

    # Correlation Matrix
    valid_cols = [m for m in TARGET_METRICS if m in df.columns]
    corr_matrix = df[valid_cols].corr().round(3).to_dict()

    eda_output = {
        "summary_statistics": summary_stats,
        "diurnal_patterns": diurnal_stats,
        "correlation_matrix": corr_matrix,
        "total_observations": len(df)
    }

    out_file = "data/eda/eda_summary.json"
    with open(out_file, "w") as f:
        json.dump(eda_output, f, indent=2)

    print(f"[+] EDA analysis completed for {len(summary_stats)} metrics and saved to {out_file}")
    return eda_output

if __name__ == "__main__":
    df = pd.read_parquet("data/historical_backfill.parquet")
    run_eda(df)
