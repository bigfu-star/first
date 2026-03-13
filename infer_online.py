from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

from models.multimodal_predictor import (
    PROCESS_PARAM_NAMES,
    PowderFeatureExtractor,
    PowderQualityPredictor,
    load_param_scaler,
)
from optim.bayes_optimizer import BayesianProcessOptimizer


def parse_args():
    parser = argparse.ArgumentParser(description="在线质量预测与参数建议")
    parser.add_argument("--config", default="configs/quality_config.yaml")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--spread_speed", type=float, required=True)
    parser.add_argument("--layer_thickness", type=float, required=True)
    parser.add_argument("--powder_flow", type=float, required=True)
    parser.add_argument("--threshold", type=float, default=0.70)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() and cfg["runtime"]["use_gpu"] else "cpu"
    tf = transforms.Compose([transforms.Resize((cfg["data"]["image_size"], cfg["data"]["image_size"])), transforms.ToTensor()])

    image = tf(Image.open(args.image_path).convert("RGB")).unsqueeze(0).to(device)
    params_raw = np.array([[args.spread_speed, args.layer_thickness, args.powder_flow]], dtype=np.float32)

    scaler = load_param_scaler(cfg["feature"]["param_scaler_path"])
    params_scaled = scaler.transform(params_raw)
    params_scaled_t = torch.tensor(params_scaled, dtype=torch.float32, device=device)

    extractor = PowderFeatureExtractor(
        cnn_backbone=cfg["feature"]["cnn_backbone"],
        vit_model_name=cfg["feature"]["vit_model_name"],
        vit_checkpoint=cfg["feature"]["vit_checkpoint"],
        vis_out_dim=cfg["feature"]["vis_out_dim"],
        process_out_dim=cfg["feature"]["process_out_dim"],
        fused_dim=cfg["feature"]["fused_dim"],
        use_gating=cfg["feature"]["use_gating"],
    ).to(device)
    extractor.eval()

    with torch.no_grad():
        out = extractor(image, params_scaled_t)
        ffused = out["f_fused"].cpu().numpy()

    predictor = PowderQualityPredictor.load(cfg["quality_predictor"]["save_dir"])
    metric_preds = predictor.predict(ffused)
    quality_score = float(predictor.quality_score(metric_preds)[0])

    trigger_optimize = quality_score < args.threshold
    suggested_params = None
    if trigger_optimize:
        # 将参数原值注入到 f_fused 的末尾 3 维（要求 feature 维度 >= 3）
        if ffused.shape[1] < 3:
            raise ValueError("Ffused 维度不足，无法注入工艺参数，请增大 fused_dim")
        ffused_with_params = ffused.copy()
        ffused_with_params[0, -3:] = params_raw[0]

        optimizer = BayesianProcessOptimizer(
            quality_predictor=predictor,
            base_feature=ffused_with_params[0],
            param_feature_indices={
                "spread_speed": ffused_with_params.shape[1] - 3,
                "layer_thickness": ffused_with_params.shape[1] - 2,
                "powder_flow": ffused_with_params.shape[1] - 1,
            },
            pbounds={
                "spread_speed": tuple(cfg["process_bounds"]["spread_speed"]),
                "layer_thickness": tuple(cfg["process_bounds"]["layer_thickness"]),
                "powder_flow": tuple(cfg["process_bounds"]["powder_flow"]),
            },
        )
        best = optimizer.optimize(n_init=cfg["bo"]["n_init"], n_iter=cfg["bo"]["n_iter"])
        suggested_params = {k: float(v) for k, v in best["params"].items()}

    result = {
        "quality_score": quality_score,
        "metric_preds": {k: float(v[0]) for k, v in metric_preds.items()},
        "trigger_optimize": trigger_optimize,
        "suggested_params": suggested_params,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
