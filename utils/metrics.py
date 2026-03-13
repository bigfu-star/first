"""质量预测评估指标工具。"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def evaluate_quality_predictions(y_true: np.ndarray, y_pred: np.ndarray, metric_names: list[str]) -> Dict[str, Dict[str, float]]:
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 形状 {y_true.shape} 与 y_pred 形状 {y_pred.shape} 不一致")
    return {name: regression_metrics(y_true[:, i], y_pred[:, i]) for i, name in enumerate(metric_names)}
