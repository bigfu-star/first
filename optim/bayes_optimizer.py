"""贝叶斯工艺参数优化器。"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from bayes_opt import BayesianOptimization

try:
    from bayes_opt.util import UtilityFunction
except Exception:  # 兼容部分版本
    UtilityFunction = None

from models.multimodal_predictor import PowderQualityPredictor

LOGGER = logging.getLogger(__name__)

PARAM_BOUNDS = {
    "spread_speed": (200.0, 400.0),
    "layer_thickness": (20.0, 100.0),
    "powder_flow": (0.08, 0.50),
}


class BayesianProcessOptimizer:
    """以 quality_score 为目标函数的参数优化器。"""

    def __init__(
        self,
        quality_predictor: PowderQualityPredictor,
        base_feature: np.ndarray,
        param_feature_indices: Dict[str, int],
        pbounds: Optional[Dict[str, tuple]] = None,
        random_state: int = 42,
    ):
        self.quality_predictor = quality_predictor
        self.pbounds = pbounds or PARAM_BOUNDS
        self.param_feature_indices = param_feature_indices
        self.base_feature = np.asarray(base_feature, dtype=np.float32).reshape(1, -1)
        self.history: List[Dict] = []

        self.optimizer = BayesianOptimization(
            f=self._objective,
            pbounds=self.pbounds,
            random_state=random_state,
            verbose=0,
        )

    def _inject_params(self, params: Dict[str, float]) -> np.ndarray:
        """将候选参数注入到特征向量。

        部署近似策略：
        - 优先使用最新一帧图像提取得到的 base_feature；
        - 若在线阶段暂无真实图像，可使用零特征作为 fallback。
        """
        feat = self.base_feature.copy()
        for name, value in params.items():
            if name not in self.param_feature_indices:
                raise KeyError(f"param_feature_indices 缺少参数索引: {name}")
            feat[:, self.param_feature_indices[name]] = float(value)
        return feat

    def _objective(self, spread_speed: float, layer_thickness: float, powder_flow: float) -> float:
        params = {
            "spread_speed": spread_speed,
            "layer_thickness": layer_thickness,
            "powder_flow": powder_flow,
        }
        x = self._inject_params(params)
        metric_preds = self.quality_predictor.predict(x)
        score = float(self.quality_predictor.quality_score(metric_preds)[0])
        return score

    def optimize(self, n_init: int = 5, n_iter: int = 20, current_image: Optional[np.ndarray] = None) -> Dict:
        del current_image
        self.optimizer.maximize(init_points=n_init, n_iter=n_iter)

        for idx, rec in enumerate(self.optimizer.res, start=1):
            best = self.optimizer.max
            log_line = {
                "iteration": idx,
                "params": rec["params"],
                "score": rec["target"],
                "best_params": best["params"],
                "best_score": best["target"],
            }
            self.history.append(log_line)
            LOGGER.info(
                "[BO] iter=%d params=%s score=%.5f | best_params=%s best_score=%.5f",
                idx,
                rec["params"],
                rec["target"],
                best["params"],
                best["target"],
            )
        return self.optimizer.max

    def adaptive_reoptimize(self, new_observations: List[Dict], n_iter: int = 10) -> Dict:
        for obs in new_observations:
            self.optimizer.register(params=obs["params"], target=float(obs["target"]))

        if UtilityFunction is not None:
            utility = UtilityFunction(kind="ei", kappa=2.5, xi=0.01)
            for i in range(n_iter):
                x_next = self.optimizer.suggest(utility)
                y_next = self._objective(**x_next)
                self.optimizer.register(params=x_next, target=y_next)
                LOGGER.info("[Adaptive-BO] iter=%d params=%s score=%.5f", i + 1, x_next, y_next)
        else:
            self.optimizer.maximize(init_points=0, n_iter=n_iter)

        return self.optimizer.max

    def save_optimization_report(self, save_path: str):
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "pbounds": self.pbounds,
            "best": self.optimizer.max,
            "history": self.history,
        }
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
