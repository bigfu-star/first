"""PowderVisionNet: 面向 LPBF 铺粉缺陷识别的轻量化 ViT 风格网络。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch import nn


def powder_ini(in_chs: int, out_chs: int) -> nn.Sequential:
    """卷积式 Stem（保留 powder_ini 思路）。"""
    return nn.Sequential(
        nn.Conv2d(in_chs, out_chs // 2, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_chs // 2),
        nn.GELU(),
        nn.Conv2d(out_chs // 2, out_chs, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_chs),
        nn.GELU(),
    )


class PowderPatch2Conv(nn.Module):
    """卷积式 patch embedding/downsample。"""

    def __init__(self, in_chans: int, embed_dim: int, patch_size: int = 3, stride: int = 2, padding: int = 1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DropPath(nn.Module):
    """Stochastic Depth（轻量实现，避免额外依赖）。"""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class MLP2d(nn.Module):
    """Conv-MLP。"""

    def __init__(self, in_dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden_dim = int(in_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(hidden_dim, in_dim, kernel_size=1),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpatialModule(nn.Module):
    """空间注意分支：DWConv -> 1x1 -> Sigmoid。"""

    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.block(x)


class ChannelModule(nn.Module):
    """通道注意分支：GAP -> 1x1 -> Sigmoid。"""

    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.block(x)


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """通道洗牌：提升组间信息交换。"""
    b, c, h, w = x.shape
    if groups <= 1 or c % groups != 0:
        return x
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, h, w)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(b, c, h, w)


class PowderLocalModule(nn.Module):
    """局部特征增强：1x1 -> DWConv3x3 -> 1x1。"""

    def __init__(self, dim: int, ratio: float = 1.0):
        super().__init__()
        mid_dim = max(8, int(dim * ratio))
        self.net = nn.Sequential(
            nn.Conv2d(dim, mid_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, stride=1, padding=1, groups=mid_dim, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.GELU(),
            nn.Conv2d(mid_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiscaleLocalFusion(nn.Module):
    """可选多尺度局部融合：1x1 + DW(3/5/3-dilation2)。"""

    def __init__(self, dim: int):
        super().__init__()
        branch_dim = max(8, dim // 4)

        def branch_dw(k: int, pad: int, dilation: int = 1) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(dim, branch_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(branch_dim),
                nn.GELU(),
                nn.Conv2d(
                    branch_dim,
                    branch_dim,
                    kernel_size=k,
                    stride=1,
                    padding=pad,
                    dilation=dilation,
                    groups=branch_dim,
                    bias=False,
                ),
                nn.GELU(),
            )

        self.b1 = nn.Sequential(nn.Conv2d(dim, branch_dim, kernel_size=1, bias=False), nn.BatchNorm2d(branch_dim), nn.GELU())
        self.b2 = branch_dw(3, 1)
        self.b3 = branch_dw(5, 2)
        self.b4 = branch_dw(3, 2, dilation=2)

        self.fuse = nn.Sequential(
            nn.Conv2d(branch_dim * 4, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)
        return self.fuse(out)


class PowderCoreOperation(nn.Module):
    """替代全局自注意力的核心操作。

    流程：
    1) 1x1 qkv 分解
    2) q/k 分别做空间+通道响应建模
    3) 局部深度卷积混合
    4) channel shuffle 强化跨组交互
    5) 与 v 进行门控融合，再投影输出
    """

    def __init__(self, dim: int, groups: int = 2, proj_drop: float = 0.0):
        super().__init__()
        self.groups = groups
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)

        self.oper_q = nn.Sequential(SpatialModule(dim), ChannelModule(dim))
        self.oper_k = nn.Sequential(SpatialModule(dim), ChannelModule(dim))

        self.local_mix = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = self.oper_q(q)
        k = self.oper_k(k)

        mix = self.local_mix(q + k)
        mix = channel_shuffle(mix, self.groups)

        out = self.proj(mix * torch.sigmoid(v))
        out = self.proj_drop(out)
        return out


class PowderCoreBlock(nn.Module):
    """核心块：Local Perception + Core Operation + MLP。"""

    def __init__(
        self,
        dim: int,
        mlp_ratio: float,
        drop: float = 0.0,
        drop_path: float = 0.0,
        use_multi_scale: bool = False,
        shuffle_groups: int = 2,
    ):
        super().__init__()
        self.local_perception = MultiscaleLocalFusion(dim) if use_multi_scale else PowderLocalModule(dim)

        self.norm1 = nn.BatchNorm2d(dim)
        self.core = PowderCoreOperation(dim, groups=shuffle_groups, proj_drop=drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MLP2d(dim, mlp_ratio=mlp_ratio, drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.local_perception(x)
        x = x + self.drop_path1(self.core(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class PowderStage(nn.Module):
    """Stage: 若需要则先下采样，再堆叠 N 个核心块。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        depth: int,
        mlp_ratio: float,
        drop: float,
        dpr: List[float],
        use_multi_scale: bool,
        shuffle_groups: int,
    ):
        super().__init__()
        self.downsample = nn.Identity() if in_dim == out_dim else PowderPatch2Conv(in_dim, out_dim)
        blocks = []
        for i in range(depth):
            blocks.append(
                PowderCoreBlock(
                    dim=out_dim,
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=dpr[i],
                    use_multi_scale=use_multi_scale,
                    shuffle_groups=shuffle_groups,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downsample(x)
        x = self.blocks(x)
        return x


@dataclass(frozen=True)
class PowderViTSpec:
    embed_dims: Tuple[int, int, int, int]
    layers: Tuple[int, int, int, int]
    mlp_ratios: Tuple[float, float, float, float]


MODEL_SPECS: Dict[str, PowderViTSpec] = {
    # 参考你提供的配置并工程化整理
    "vit_xs": PowderViTSpec((48, 56, 112, 220), (2, 2, 4, 2), (2.0, 2.5, 3.0, 2.0)),
    "vit_s": PowderViTSpec((48, 64, 128, 256), (3, 3, 6, 3), (2.0, 2.5, 3.0, 2.0)),
    "vit_m": PowderViTSpec((64, 96, 192, 384), (3, 3, 6, 3), (2.5, 3.0, 3.5, 2.5)),
}


class PowderVisionNet(nn.Module):
    """LPBF 铺粉缺陷识别主模型（正式实现）。"""

    def __init__(
        self,
        model_name: str = "vit_s",
        num_classes: int = 5,
        in_chans: int = 3,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        use_multi_scale: bool = False,
        shuffle_groups: int = 2,
    ):
        super().__init__()
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unsupported model_name={model_name}, choose from {list(MODEL_SPECS.keys())}")

        spec = MODEL_SPECS[model_name]
        self.model_name = model_name
        self.feature_dim = spec.embed_dims[-1]

        self.patch_embed = powder_ini(in_chans, spec.embed_dims[0])

        total_blocks = sum(spec.layers)
        dpr = torch.linspace(0, drop_path_rate, total_blocks).tolist()

        stages = []
        dp_offset = 0
        for i in range(len(spec.layers)):
            in_dim = spec.embed_dims[i - 1] if i > 0 else spec.embed_dims[0]
            out_dim = spec.embed_dims[i]
            depth = spec.layers[i]
            stage_dpr = dpr[dp_offset: dp_offset + depth]
            dp_offset += depth

            stages.append(
                PowderStage(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    depth=depth,
                    mlp_ratio=spec.mlp_ratios[i],
                    drop=drop_rate,
                    dpr=stage_dpr,
                    use_multi_scale=use_multi_scale,
                    shuffle_groups=shuffle_groups,
                )
            )
        self.stages = nn.ModuleList(stages)

        self.norm = nn.BatchNorm2d(self.feature_dim)
        self.head = nn.Linear(self.feature_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        x = self.patch_embed(x)
        stage_features: List[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            stage_features.append(x)

        x = self.norm(x)
        emb = x.flatten(2).mean(dim=-1)
        return emb, stage_features

    def forward(self, x: torch.Tensor, return_features: bool = False):
        emb, stage_features = self.forward_features(x)
        logits = self.head(emb)
        if return_features:
            return logits, {"embedding": emb, "stage_features": stage_features}
        return logits


def build_powder_vit(model_name: str = "vit_s", num_classes: int = 5, **kwargs) -> PowderVisionNet:
    return PowderVisionNet(model_name=model_name, num_classes=num_classes, **kwargs)
