# 金属 LPBF 铺粉缺陷识别（轻量化 PowderVisionNet）

本项目当前仅实现**图像级缺陷分类主线**，用于“金属 LPBF 铺粉过程检测”开题与工程落地。

## 1. 项目目录

```text
.
├── configs/
│   └── vit_config.yaml
├── data/
│   ├── __init__.py
│   └── dataset.py
├── models/
│   ├── __init__.py
│   └── powder_vit.py
├── utils/
│   ├── __init__.py
│   ├── gradcam_utils.py
│   └── metrics.py
├── train_vit.py
├── requirements.txt
└── README.md
```

## 2. 缺陷类别
固定 5 类：
- `normal`
- `scratch`
- `uneven_spread`
- `particle_pileup`
- `interface_blur`

## 3. 模型结构（PowderVisionNet）
`models/powder_vit.py` 已实现以下关键结构：
- 卷积式 patch embedding（`powder_ini` + `PowderPatch2Conv`）
- `SpatialModule`
- `ChannelModule`
- `PowderCoreOperation`
- `channel_shuffle`
- `PowderLocalModule`
- 可选 `MultiscaleLocalFusion`
- 多尺度模型配置：`vit_xs / vit_s / vit_m`

设计目标：
- 不使用标准全局 Softmax 自注意力，改为“空间-通道解耦 + 局部混合”，降低复杂度；
- 强化局部交互，适配 LPBF 场景实时性要求。

## 4. 数据格式

```text
data/
├── images/
│   ├── sample_0001.jpg
│   └── ...
└── annotations.csv
```

`annotations.csv` 至少包含：
- `image_name`
- `label`

其中 `label` 必须是上述 5 类之一。

## 5. 训练

```bash
python train_vit.py --config configs/vit_config.yaml
```

训练输出：
- `accuracy`
- `macro_f1`
- `confusion matrix`
- best checkpoint: `artifacts/vit/best.pt`

## 6. Grad-CAM 可视化
- 工具：`utils/gradcam_utils.py`
- 训练脚本支持训练结束后自动导出 1 张 Grad-CAM 示例图（默认开启）
- 导出路径：`artifacts/vit/gradcam_*.png`

## 7. 依赖安装

```bash
pip install -r requirements.txt
```
