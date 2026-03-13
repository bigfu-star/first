"""Grad-CAM 可视化工具（适配 PowderVisionNet）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    """基础 Grad-CAM。

    使用方式：
    1) 传入模型和目标层（建议最后一个 stage 的最后一个 block）
    2) 调用 generate(...) 生成热力图
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._fwd_handle = None
        self._bwd_handle = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, grad_input, grad_output):
            del grad_input
            self.gradients = grad_output[0].detach()

        self._fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(backward_hook)

    def remove_hooks(self):
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
        if self._bwd_handle is not None:
            self._bwd_handle.remove()

    def generate(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        if x.ndim != 4 or x.shape[0] != 1:
            raise ValueError("GradCAM 当前仅支持单张图输入，形状应为 [1, C, H, W]")

        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[:, class_idx].sum()
        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("未捕获激活或梯度，请检查 target_layer 选择。")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(0).squeeze(0).cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def save_cam_overlay(image_tensor: torch.Tensor, cam: np.ndarray, save_path: str, alpha: float = 0.45):
    """保存 CAM 叠加图。

    Args:
        image_tensor: [C,H,W]，取值建议 0~1。
        cam: [H,W]，已归一化热力图。
        save_path: 输出路径。
        alpha: 热力图透明度。
    """
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    image = np.clip(image, 0.0, 1.0)

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.imshow(cam, cmap="jet", alpha=alpha)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_file, dpi=180, bbox_inches="tight", pad_inches=0.0)
    plt.close()
