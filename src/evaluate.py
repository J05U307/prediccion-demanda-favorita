"""Métricas de evaluación: MAE, RMSE, RMSLE y R²."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def rmsle(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def metricas(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "RMSLE": rmsle(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }
