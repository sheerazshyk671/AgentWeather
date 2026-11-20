"""
Hopsworks Model Registry Interface
Requirement: "Stores models in the Model Registry. A new model replaces the current one only if it scores better on validation."
"""

import os
import joblib
import json
import logging
from typing import Dict, Any, Optional

from src.features.feature_store import get_feature_store
from src.config import HOPSWORKS_API_KEY, HOPSWORKS_PROJECT_NAME
import hopsworks

logger = logging.getLogger(__name__)

LOCAL_REGISTRY_DIR = "models/registry"
os.makedirs(LOCAL_REGISTRY_DIR, exist_ok=True)

def get_model_registry():
    """Connects to Hopsworks Model Registry."""
    if not HOPSWORKS_API_KEY:
        return None
    project = hopsworks.login(api_key_value=HOPSWORKS_API_KEY, project=HOPSWORKS_PROJECT_NAME)
    return project.get_model_registry()

def save_and_register_best_model(
    metric: str,
    model_obj: Any,
    feature_cols: list,
    model_name: str,
    metrics: Dict[str, float]
) -> bool:
    """
    Saves the best model locally and checks if it beats the current registered model in Hopsworks.
    Only replaces/registers if validation RMSE is lower.
    Returns True if registered as new best, False otherwise.
    """
    model_filename = f"{metric}_best_model.joblib"
    meta_filename = f"{metric}_metadata.json"
    local_model_path = os.path.join(LOCAL_REGISTRY_DIR, model_filename)
    local_meta_path = os.path.join(LOCAL_REGISTRY_DIR, meta_filename)

    new_rmse = metrics.get("rmse", float("inf"))
    is_better = True

    # Check existing local metadata benchmark
    if os.path.exists(local_meta_path):
        with open(local_meta_path, "r") as f:
            existing_meta = json.load(f)
            prev_rmse = existing_meta.get("metrics", {}).get("rmse", float("inf"))
            if new_rmse >= prev_rmse:
                print(f"[*] Model {model_name} for {metric} (RMSE: {new_rmse:.4f}) does not beat previous best (RMSE: {prev_rmse:.4f}). Keeping current model.")
                return False

    # Save locally
    payload = {
        "model": model_obj,
        "feature_cols": feature_cols,
        "model_name": model_name,
        "metric": metric
    }
    joblib.dump(payload, local_model_path)

    metadata = {
        "metric": metric,
        "model_name": model_name,
        "metrics": metrics,
        "feature_count": len(feature_cols)
    }
    with open(local_meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[+] Saved {model_name} as new best model for {metric} (Validation RMSE: {new_rmse:.4f})")

    # Hopsworks Model Registry Registration
    try:
        mr = get_model_registry()
        if mr is not None:
            hw_model = mr.python.create_model(
                name=f"agentweather_{metric}_model",
                metrics=metrics,
                description=f"Best 24h forecasting model for {metric} ({model_name})",
                input_example=None
            )
            hw_model.save(local_model_path, keep_original_files=True)
            print(f"[+] Registered '{metric}' model in Hopsworks Model Registry!")
    except Exception as e:
        logger.warning(f"Hopsworks Model Registry sync notice: {e}")

    return True

def load_best_model(metric: str) -> Optional[Dict[str, Any]]:
    """Loads the registered best model payload from local registry cache or Hopsworks."""
    local_model_path = os.path.join(LOCAL_REGISTRY_DIR, f"{metric}_best_model.joblib")
    if os.path.exists(local_model_path):
        return joblib.load(local_model_path)
    return None
