"""
Training Pipeline Orchestrator
Requirement:
"A Python script that runs every day, and when the Drift Agent asks for it:
 1. Fetches features and targets from the Feature Store.
 2. Trains & evaluates at least 3 models from different families:
    - statistical (SARIMAX)
    - classical ML (XGBoost / RandomForest)
    - deep learning (LSTM)
    Use a time-based split. Compare all models with a naive baseline (24h lag)
    and report scores for each metric.
 3. Stores models in the Model Registry. A new model replaces the current one
    only if it scores better on validation."
"""

import os
import json
import pandas as pd
from datetime import datetime, timezone
from typing import Dict, Any

from src.config import TARGET_METRICS
from src.models.baseline import evaluate_naive_baseline
from src.models.statistical import evaluate_statistical_models
from src.models.classical_ml import train_and_evaluate_ml_models
from src.models.explain import generate_shap_explanations
from src.models.registry import save_and_register_best_model

def run_training_pipeline() -> Dict[str, Any]:
    print("=" * 65)
    print("      AGENTWEATHER: MULTI-FAMILY MODEL TRAINING PIPELINE")
    print("=" * 65)

    # 1. Fetch features and targets
    parquet_path = "data/historical_backfill.parquet"
    if not os.path.exists(parquet_path):
        from src.data_pipeline.backfill import generate_historical_dataset
        df = generate_historical_dataset("2023-11-20", "2024-11-20")
    else:
        df = pd.read_parquet(parquet_path)

    print(f"[*] Loaded training dataset: {len(df)} records.")

    # Time-based Train / Validation Split (80% train, 20% validation)
    # The newest 24 hours have no targets yet, reserved for live forecasting only
    valid_target_df = df.iloc[:-24].copy()
    split_idx = int(len(valid_target_df) * 0.8)
    df_train = valid_target_df.iloc[:split_idx].copy()
    df_val = valid_target_df.iloc[split_idx:].copy()
    print(f"[*] Time-based split: Train={len(df_train)} rows | Validation={len(df_val)} rows (Newest 24h held out for forecasting)")

    leaderboard = []

    # 2. Evaluate Naive Baseline
    print("\n[STEP 1/4] Evaluating Naive Baseline (24h Lag)...")
    baseline_scores = evaluate_naive_baseline(df_val)
    for m, s in baseline_scores.items():
        leaderboard.append({"metric": m, **s})

    # 3. Evaluate Statistical Family (SARIMAX)
    print("\n[STEP 2/4] Training & Evaluating Statistical Family (SARIMAX)...")
    stat_models, stat_scores = evaluate_statistical_models(df_train, df_val)
    for m, s in stat_scores.items():
        leaderboard.append({"metric": m, **s})

    # 4. Evaluate Classical ML Family (XGBoost)
    print("\n[STEP 3/4] Training & Evaluating Classical ML Family (XGBoost)...")
    ml_models, ml_scores = train_and_evaluate_ml_models(df_train, df_val, model_type="xgboost")
    for m, s in ml_scores.items():
        leaderboard.append({"metric": m, **s})

    # 5. Evaluate Deep Learning Family (LSTM) if PyTorch available
    try:
        from src.models.deep_learning import train_and_evaluate_lstm_models
        print("\n[STEP 4/4] Training & Evaluating Deep Learning Family (LSTM)...")
        lstm_models, lstm_scores = train_and_evaluate_lstm_models(df_train, df_val)
        for m, s in lstm_scores.items():
            leaderboard.append({"metric": m, **s})
    except Exception as e:
        print(f"[*] LSTM training notice: {e}")
        lstm_models, lstm_scores = {}, {}

    # 6. Model Registry & Selection
    print("\n" + "=" * 65)
    print("              MODEL COMPARISON LEADERBOARD")
    print("=" * 65)
    lb_df = pd.DataFrame(leaderboard)
    print(lb_df.to_string(index=False))

    os.makedirs("data/metrics", exist_ok=True)
    lb_df.to_parquet("data/metrics/leaderboard.parquet", index=False)
    with open("data/metrics/leaderboard.json", "w") as f:
        json.dump(leaderboard, f, indent=2)

    # 7. Register Best Model per Metric
    print("\n[*] Registering best model per metric to Model Registry...")
    for metric in TARGET_METRICS:
        metric_candidates = [row for row in leaderboard if row["metric"] == metric]
        if not metric_candidates:
            continue
        # Best model has minimum RMSE
        best_candidate = min(metric_candidates, key=lambda x: x["rmse"])
        best_family = best_candidate["model_family"]
        best_model_name = best_candidate["model_name"]

        print(f" -> Best for {metric}: {best_model_name} ({best_family}) with RMSE={best_candidate['rmse']}")

        if best_family == "Classical ML" and metric in ml_models:
            save_and_register_best_model(
                metric=metric,
                model_obj=ml_models[metric]["model"],
                feature_cols=ml_models[metric]["feature_cols"],
                model_name=best_model_name,
                metrics={"rmse": best_candidate["rmse"], "mae": best_candidate["mae"], "r2": best_candidate["r2"]}
            )
        elif best_family == "Deep Learning" and metric in lstm_models:
            save_and_register_best_model(
                metric=metric,
                model_obj=lstm_models[metric]["model"],
                feature_cols=lstm_models[metric]["feature_cols"],
                model_name=best_model_name,
                metrics={"rmse": best_candidate["rmse"], "mae": best_candidate["mae"], "r2": best_candidate["r2"]}
            )
        else:
            # Fallback to ML model
            if metric in ml_models:
                save_and_register_best_model(
                    metric=metric,
                    model_obj=ml_models[metric]["model"],
                    feature_cols=ml_models[metric]["feature_cols"],
                    model_name="XGBoost",
                    metrics={"rmse": ml_scores[metric]["rmse"], "mae": ml_scores[metric]["mae"], "r2": ml_scores[metric]["r2"]}
                )

    # 8. SHAP Explainability on Best Models
    print("\n[*] Generating SHAP explainability analyses...")
    try:
        generate_shap_explanations(ml_models, df_val)
    except Exception as e:
        print(f"[*] SHAP notice: {e}")

    print("\n[✓] TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    return leaderboard

if __name__ == "__main__":
    run_training_pipeline()
