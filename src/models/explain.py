"""
Model Explainability Module (SHAP & Feature Importance)
Requirement: "Explain your models with SHAP, LIME or another explainability method."
Generates:
1. SHAP TreeExplainer values for the top features
2. Global feature importance rankings per metric
3. Saves summary data to data/explainability for Streamlit Dashboard display
"""

import os
import json
import numpy as np
import pandas as pd
import shap
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

def generate_shap_explanations(models_dict: Dict[str, Any], df_sample: pd.DataFrame, max_features: int = 10) -> Dict[str, Any]:
    """
    Computes SHAP values and top feature importances for trained tree models.
    """
    os.makedirs("data/explainability", exist_ok=True)
    explanations = {}

    for metric, model_info in models_dict.items():
        model = model_info.get("model")
        feature_cols = model_info.get("feature_cols", [])

        if not hasattr(model, "predict") or not feature_cols:
            continue

        valid_df = df_sample[feature_cols].dropna().head(100)
        if len(valid_df) == 0:
            continue

        try:
            # TreeExplainer for XGBoost / RandomForest
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(valid_df)

            # Mean absolute SHAP value per feature
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            importance_series = pd.Series(mean_abs_shap, index=feature_cols).sort_values(ascending=False)

            top_features = importance_series.head(max_features).to_dict()

            explanations[metric] = {
                "top_features": {k: round(float(v), 4) for k, v in top_features.items()},
                "most_influential_feature": importance_series.index[0],
                "explanation_summary": f"Top predictor for {metric} is {importance_series.index[0]} (SHAP importance: {importance_series.iloc[0]:.4f})"
            }
        except Exception as e:
            logger.warning(f"Could not compute SHAP for {metric}: {e}")

    # Save to disk for dashboard integration
    out_file = "data/explainability/shap_summary.json"
    with open(out_file, "w") as f:
        json.dump(explanations, f, indent=2)

    print(f"[+] SHAP explanations generated for {len(explanations)} metrics and saved to {out_file}")
    return explanations

if __name__ == "__main__":
    pass
