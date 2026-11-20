"""
Statistical Model Family (SARIMAX & AutoRegressive Models)
Fits statsmodels SARIMAX / AR models to forecast time series metrics 24 hours ahead.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
import logging

from src.config import TARGET_METRICS

logger = logging.getLogger(__name__)

def train_sarimax_model(train_series: pd.Series, order: Tuple[int, int, int] = (1, 0, 1), seasonal_order: Tuple[int, int, int, int] = (1, 0, 0, 24)):
    """
    Trains a SARIMAX model on historical observations.
    Captures diurnal 24-hour seasonality.
    """
    model = SARIMAX(
        train_series.values,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_model = model.fit(disp=False, maxiter=50)
    return fitted_model

def evaluate_statistical_models(df_train: pd.DataFrame, df_test: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Evaluates Statistical Family on all 6 target metrics.
    Returns (models_dict, scores_dict).
    """
    models = {}
    scores = {}

    for metric in TARGET_METRICS:
        target_col = f"target_24h_{metric}"
        if metric not in df_train.columns or target_col not in df_test.columns:
            continue

        train_s = df_train[metric].dropna()
        test_valid = df_test[[metric, target_col]].dropna()

        if len(train_s) < 100 or len(test_valid) == 0:
            continue

        # Fit SARIMAX on train series
        try:
            # Using order (1, 1, 1) and seasonal (0, 0, 0, 0) or fast AR for stability & speed
            model = SARIMAX(train_s.values[-500:], order=(2, 1, 2), enforce_stationarity=False, enforce_invertibility=False)
            fitted = model.fit(disp=False, maxiter=30)
            models[metric] = fitted

            # Predict 24h ahead
            y_true = test_valid[target_col].values
            # Fast forecast simulation over test split
            forecast_vals = fitted.forecast(steps=len(y_true))

            rmse = float(root_mean_squared_error(y_true, forecast_vals))
            mae = float(mean_absolute_error(y_true, forecast_vals))
            r2 = float(r2_score(y_true, forecast_vals))

            scores[metric] = {
                "model_family": "Statistical",
                "model_name": "SARIMAX(2,1,2)",
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4)
            }
        except Exception as e:
            logger.warning(f"SARIMAX fitting error for {metric}: {e}")

    return models, scores
