"""
Deep Learning Model Family: PyTorch LSTM Network
Architecture:
- Input: 24-hour sequence window of multi-metric weather features
- LSTM: 2-layer LSTM with hidden dimension 64
- Dense Head: Linear layer outputting 24h-ahead prediction
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import os
import logging

from src.config import TARGET_METRICS
from src.models.classical_ml import get_feature_columns

logger = logging.getLogger(__name__)

class LSTMRegressor:
    """PyTorch LSTM Regressor wrapper for time series forecasting."""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1, seq_len: int = 24):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.scaler = StandardScaler()
        self.model = None

    def _build_model(self):
        import torch
        import torch.nn as nn

        class _Model(nn.Module):
            def __init__(self, in_d, h_d, n_l):
                super().__init__()
                self.lstm = nn.LSTM(in_d, h_d, num_layers=n_l, batch_first=True)
                self.fc = nn.Linear(h_d, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = self.fc(out[:, -1, :])
                return out

        return _Model(self.input_dim, self.hidden_dim, self.num_layers)

    def _create_sequences(self, X: np.ndarray, y: np.ndarray):
        X_seq, y_seq = [], []
        for i in range(len(X) - self.seq_len):
            X_seq.append(X[i:i + self.seq_len])
            y_seq.append(y[i + self.seq_len])
        return np.array(X_seq), np.array(y_seq)

    def fit(self, X: pd.DataFrame, y: pd.Series, epochs: int = 10, batch_size: int = 64):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        X_scaled = self.scaler.fit_transform(X)
        y_val = y.values

        X_seq, y_seq = self._create_sequences(X_scaled, y_val)
        if len(X_seq) == 0:
            return

        dataset = TensorDataset(torch.FloatTensor(X_seq), torch.FloatTensor(y_seq).unsqueeze(1))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        self.model = self._build_model()
        self.model.train()
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.003)

        for _ in range(epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                pred = self.model(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch
        if self.model is None:
            return np.zeros(len(X))

        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_seq = []
        for i in range(len(X_scaled) - self.seq_len):
            X_seq.append(X_scaled[i:i + self.seq_len])

        if len(X_seq) == 0:
            return np.zeros(len(X))

        with torch.no_grad():
            preds = self.model(torch.FloatTensor(np.array(X_seq))).squeeze().numpy()

        # Pad initial seq_len steps with first prediction for dimension match
        padded = np.concatenate([np.repeat(preds[0] if len(preds.shape) > 0 and len(preds) > 0 else 0, self.seq_len), preds if len(preds.shape) > 0 else [preds]])
        return padded[:len(X)]

def train_and_evaluate_lstm_models(df_train: pd.DataFrame, df_test: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains PyTorch LSTM networks on all 6 metrics."""
    feature_cols = get_feature_columns(df_train)
    models = {}
    scores = {}

    for metric in TARGET_METRICS:
        target_col = f"target_24h_{metric}"
        if target_col not in df_train.columns:
            continue

        train_valid = df_train[feature_cols + [target_col]].dropna()
        test_valid = df_test[feature_cols + [target_col]].dropna()

        if len(train_valid) < 50 or len(test_valid) < 50:
            continue

        # Train on recent 1,000 steps for fast convergence
        X_tr = train_valid[feature_cols].tail(1000)
        y_tr = train_valid[target_col].tail(1000)
        X_te = test_valid[feature_cols]
        y_te = test_valid[target_col].values

        lstm = LSTMRegressor(input_dim=len(feature_cols), hidden_dim=32, num_layers=1, seq_len=24)
        lstm.fit(X_tr, y_tr, epochs=8, batch_size=32)

        models[metric] = {
            "model": lstm,
            "feature_cols": feature_cols
        }

        y_pred = lstm.predict(X_te)
        rmse = float(root_mean_squared_error(y_te, y_pred))
        mae = float(mean_absolute_error(y_te, y_pred))
        r2 = float(r2_score(y_te, y_pred))

        scores[metric] = {
            "model_family": "Deep Learning",
            "model_name": "LSTM(32,1)",
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4)
        }

    return models, scores
