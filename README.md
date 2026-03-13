# LPBF 多模态铺粉质量预测 + 贝叶斯优化

本版本仅包含以下主线：
1. 图像特征（CNN + 已训练 PowderVisionNet）与工艺参数融合
2. 基于 LightGBM 的三指标质量预测
3. 基于质量评分的贝叶斯工艺参数优化
4. 在线推断接口（质量评分 + 参数建议）

---

## 目录结构（核心）

```text
.
├── models/
│   └── multimodal_predictor.py
├── optim/
│   └── bayes_optimizer.py
├── utils/
│   └── metrics.py
├── configs/
│   └── quality_config.yaml
├── extract_features.py
├── train_quality_predictor.py
├── infer_online.py
└── README.md
```

---

## 固定业务约束

### 质量指标（固定）
- `surface_flatness`
- `interface_error`
- `defect_density`

### 质量评分权重（固定）
- surface_flatness: **0.40**（越大越好）
- interface_error: **0.35**（越小越好）
- defect_density: **0.25**（越小越好）

### 贝叶斯优化变量（固定）
- `spread_speed`
- `layer_thickness`
- `powder_flow`

---

## 模型结构（严格）

```text
图像 -> CNNBranch + TransformerBranch -> Fvis
参数 -> StandardScaler + ProcessParamEncoder -> Fprocess
concat(Fvis, Fprocess) -> Ffused
Ffused -> LightGBM(3个子模型)
预测指标 -> quality_score -> BayesianOptimization
```

其中 TransformerBranch 直接加载已训练好的 `PowderVisionNet checkpoint`，不重新实现 ViT 主干。

---

## 运行顺序

### 1) 提取 Ffused 特征
```bash
python extract_features.py --config configs/quality_config.yaml --split train
python extract_features.py --config configs/quality_config.yaml --split val
```

### 2) 训练 LightGBM 质量预测器
```bash
python train_quality_predictor.py --config configs/quality_config.yaml
```

### 3) 在线推断（包含可选优化）
```bash
python infer_online.py \
  --config configs/quality_config.yaml \
  --image_path data/images/demo.jpg \
  --spread_speed 300 \
  --layer_thickness 50 \
  --powder_flow 0.20
```

在线返回格式：
```json
{
  "quality_score": 0.0,
  "metric_preds": {
    "surface_flatness": 0.0,
    "interface_error": 0.0,
    "defect_density": 0.0
  },
  "trigger_optimize": false,
  "suggested_params": null
}
```

---

## 数据说明

`annotations.csv` 至少应包含：
- `image_name`
- `spread_speed`
- `layer_thickness`
- `powder_flow`
- `surface_flatness`
- `interface_error`
- `defect_density`

并通过 `image_name` 与图像文件一一对应。
