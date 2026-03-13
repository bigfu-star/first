"""分类评估指标工具。"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, np.ndarray | float]:
    """返回准确率、macro_f1、混淆矩阵。"""
    if len(y_true) == 0:
        raise ValueError("y_true 为空，无法计算指标")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
