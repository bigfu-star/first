"""多模态铺粉质量预测模块。

严格遵循流程：
图像 -> CNNBranch + TransformerBranch -> Fvis
参数 -> StandardScaler + ProcessParamEncoder -> Fprocess
concat(Fvis, Fprocess) -> Ffused
Ffused -> LightGBM 三个子模型
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torchvision import models

from models.powder_vit import PowderVisionNet

LOGGER = logging.getLogger(__name__)

PROCESS_PARAM_NAMES = ["spread_speed", "layer_thickness", "powder_flow"]
QUALITY_METRICS = ["surface_flatness", "interface_error", "defect_density"]
QUALITY_WEIGHTS = {
    "surface_flatness": 0.40,
    "interface_error": 0.35,
    "defect_density": 0.25,
}


class CNNBranch(nn.Module):
    """局部纹理分支：ResNet18/ResNet50 可配置。"""

    def __init__(self, backbone: str = "resnet18", pretrained: bool = True, out_dim: int = 256):
        super().__init__()
        if backbone == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            feat_dim = 512
        elif backbone == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            feat_dim = 2048
        else:
            raise ValueError("CNNBranch 仅支持 resnet18/resnet50")

        self.encoder = nn.Sequential(*list(net.children())[:-1])
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x).flatten(1)
        return self.projector(feat)


class TransformerBranch(nn.Module):
    """全局语义分支：加载训练好的 PowderVisionNet checkpoint。"""

    def __init__(
        self,
        model_name: str = "vit_s",
        checkpoint_path: Optional[str] = None,
        out_dim: int = 256,
    ):
        super().__init__()
        self.backbone = PowderVisionNet(model_name=model_name, num_classes=5)

        if checkpoint_path:
            ckpt_path = Path(checkpoint_path)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"PowderVisionNet checkpoint 不存在: {ckpt_path}")
            payload = torch.load(ckpt_path, map_location="cpu")
            state_dict = payload.get("model", payload)
            missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
            LOGGER.info("加载 PowderVisionNet 权重完成，missing=%s, unexpected=%s", missing, unexpected)

        self.projector = nn.Sequential(
            nn.Linear(self.backbone.feature_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, feats = self.backbone(x, return_features=True)
        return self.projector(feats["embedding"])


class ProcessParamEncoder(nn.Module):
    """工艺参数编码器（输入为 StandardScaler 后参数）。"""

    def __init__(self, in_dim: int = 3, hidden_dim: int = 64, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiModalFusionHead(nn.Module):
    """融合头：concat(Fvis, Fprocess) -> Ffused。"""

    def __init__(self, vis_dim: int, process_dim: int, fused_dim: int = 256, use_gating: bool = True):
        super().__init__()
        self.use_gating = use_gating
        concat_dim = vis_dim + process_dim

        if use_gating:
            self.gate = nn.Sequential(
                nn.Linear(concat_dim, 2),
                nn.Softmax(dim=-1),
            )

        self.fuse = nn.Sequential(
            nn.Linear(concat_dim, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.GELU(),
        )

    def forward(self, f_vis: torch.Tensor, f_process: torch.Tensor) -> torch.Tensor:
        if self.use_gating:
            w = self.gate(torch.cat([f_vis, f_process], dim=1))
            f_vis = f_vis * w[:, 0:1]
            f_process = f_process * w[:, 1:2]
        ffused = torch.cat([f_vis, f_process], dim=1)
        return self.fuse(ffused)


class PowderFeatureExtractor(nn.Module):
    """正式实现：多模态特征提取器。"""

    def __init__(
        self,
        cnn_backbone: str = "resnet18",
        vit_model_name: str = "vit_s",
        vit_checkpoint: Optional[str] = None,
        vis_out_dim: int = 256,
        process_out_dim: int = 64,
        fused_dim: int = 256,
        use_gating: bool = True,
    ):
        super().__init__()
        self.cnn_branch = CNNBranch(backbone=cnn_backbone, pretrained=True, out_dim=vis_out_dim)
        self.transformer_branch = TransformerBranch(
            model_name=vit_model_name,
            checkpoint_path=vit_checkpoint,
            out_dim=vis_out_dim,
        )
        self.param_encoder = ProcessParamEncoder(in_dim=3, hidden_dim=64, out_dim=process_out_dim)
        self.fusion_head = MultiModalFusionHead(
            vis_dim=vis_out_dim * 2,
            process_dim=process_out_dim,
            fused_dim=fused_dim,
            use_gating=use_gating,
        )
        self.output_dim = fused_dim

    def forward(self, images: torch.Tensor, params_scaled: torch.Tensor) -> Dict[str, torch.Tensor]:
        f_cnn = self.cnn_branch(images)
        f_trans = self.transformer_branch(images)
        f_vis = torch.cat([f_cnn, f_trans], dim=1)

        f_process = self.param_encoder(params_scaled)
        f_fused = self.fusion_head(f_vis, f_process)

        return {
            "f_vis": f_vis,
            "f_process": f_process,
            "f_fused": f_fused,
        }


@torch.no_grad()
def extract_features(
    feature_extractor: PowderFeatureExtractor,
    dataloader: Iterable,
    scaler: StandardScaler,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """离线特征提取。

    dataloader batch 需包含：
    - image: Tensor [B,3,H,W]
    - process_params: Tensor [B,3]（原始参数）
    - quality_targets: Tensor [B,3]
    - image_name: list[str]
    """
    feature_extractor.eval().to(device)

    feats, raw_params, targets, names = [], [], [], []
    for batch in dataloader:
        images = batch["image"].to(device)
        params_raw = batch["process_params"].cpu().numpy()
        params_scaled = scaler.transform(params_raw)
        params_scaled_t = torch.tensor(params_scaled, dtype=torch.float32, device=device)

        out = feature_extractor(images, params_scaled_t)
        feats.append(out["f_fused"].cpu().numpy())
        raw_params.append(params_raw)
        targets.append(batch["quality_targets"].cpu().numpy())
        names.extend(batch["image_name"])

    return (
        np.concatenate(feats, axis=0),
        np.concatenate(raw_params, axis=0),
        np.concatenate(targets, axis=0),
        names,
    )


class PowderQualityPredictor:
    """LightGBM 多目标回归器（每个指标单独一个子模型）。"""

    def __init__(self, lgb_params: Optional[Dict] = None):
        self.models: Dict[str, lgb.LGBMRegressor] = {}
        self.metric_names = QUALITY_METRICS.copy()
        default_params = {
            "objective": "regression",
            "learning_rate": 0.03,
            "n_estimators": 500,
            "num_leaves": 31,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": 42,
            "n_jobs": -1,
        }
        self.lgb_params = {**default_params, **(lgb_params or {})}

    def train(self, x_train: np.ndarray, y_train: np.ndarray):
        for idx, metric in enumerate(self.metric_names):
            model = lgb.LGBMRegressor(**self.lgb_params)
            model.fit(x_train, y_train[:, idx])
            self.models[metric] = model

    def predict(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        if not self.models:
            raise RuntimeError("质量预测模型尚未训练或加载")
        return {metric: self.models[metric].predict(x) for metric in self.metric_names}

    def predict_matrix(self, x: np.ndarray) -> np.ndarray:
        preds = self.predict(x)
        return np.stack([preds[m] for m in self.metric_names], axis=1)

    @staticmethod
    def quality_score(metric_preds: Dict[str, np.ndarray]) -> np.ndarray:
        sf = np.clip(metric_preds["surface_flatness"], 0.0, 1.0)  # 越大越好
        ie = np.clip(metric_preds["interface_error"], 0.0, 1.0)   # 越小越好
        dd = np.clip(metric_preds["defect_density"], 0.0, 1.0)    # 越小越好
        score = 0.40 * sf + 0.35 * (1.0 - ie) + 0.25 * (1.0 - dd)
        return np.clip(score, 0.0, 1.0)

    def save(self, save_dir: str):
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        for metric, model in self.models.items():
            joblib.dump(model, save_path / f"lgbm_{metric}.pkl")

        (save_path / "meta.json").write_text(
            json.dumps({"metric_names": self.metric_names, "lgb_params": self.lgb_params}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, save_dir: str) -> "PowderQualityPredictor":
        save_path = Path(save_dir)
        meta_path = save_path / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"未找到模型元信息文件: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        obj = cls(lgb_params=meta.get("lgb_params", {}))
        obj.metric_names = meta.get("metric_names", QUALITY_METRICS)

        for metric in obj.metric_names:
            model_path = save_path / f"lgbm_{metric}.pkl"
            if not model_path.exists():
                raise FileNotFoundError(f"缺少子模型文件: {model_path}")
            obj.models[metric] = joblib.load(model_path)
        return obj


def save_param_scaler(scaler: StandardScaler, save_path: str):
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, p)


def load_param_scaler(path: str) -> StandardScaler:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"参数 scaler 文件不存在: {p}")
    return joblib.load(p)
