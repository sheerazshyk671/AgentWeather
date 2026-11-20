"""
Classical Machine Learning Family (Random Forest & XGBoost)
Trains tree-based ensembles to predict 24-hour ahead targets for each metric.
Computes RMSE, MAE, R², and extracts feature importances.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import logging

from src.config import TARGET_METRICS

logger = logging.getLogger(__name__)

def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Extracts all engineered numerical feature columns, excluding target and metadata columns."""
    exclude_prefixes = ["target_24h_", "timestamp", "city", "fused_at", "source"]
    feature_cols = [
        c for c in df.columns
        if not any(c.startswith(p) for p in exclude_prefixes)
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    return feature_cols

def train_and_evaluate_ml_models(df_train: pd.DataFrame, df_test: pd.DataFrame, model_type: str = "xgboost") -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Trains and evaluates either 'xgboost' or 'random_forest' for all 6 target metrics.
    Returns (fitted_models_dict, evaluation_scores_dict).
    """
    feature_cols = get_feature_columns(df_train)
    models = {}
    scores = {}

    for metric in TARGET_METRICS:
        target_col = f"target_24h_{metric}"
        if target_col not in df_train.columns:
            continue

        train_valid = df_train[feature_cols + [target_col]].dropna()
        test_valid = df_test[feature_cols + [target_col]].dropna()

        if len(train_valid) == 0 or len(test_valid) == 0:
            continue

        X_train, y_train = train_valid[feature_cols], train_valid[target_col]
        X_test, y_test = test_valid[feature_cols], test_valid[target_col]

        if model_type.lower() == "xgboost":
            model = XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.08,
                random_state=42,
                n_jobs=-1
            )
            model_name = "XGBoost"
        else:
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=8,
                random_state=42,
                n_jobs=-1
            )
            model_name = "RandomForest"

        model.fit(X_train, y_train)
        models[metric] = {
            "model": model,
            "feature_cols": feature_cols
        }

        # Predict & Evaluate
        y_pred = model.predict(X_test)
        rmse = float(root_mean_squared_error(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))

        scores[metric] = {
            "model_family": "Classical ML",
            "model_name": model_name,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4)
        }

    return models, scores
