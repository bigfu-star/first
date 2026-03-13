from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import yaml

from models.multimodal_predictor import QUALITY_METRICS, PowderQualityPredictor
from utils.metrics import evaluate_quality_predictions

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("train_quality_predictor")


def parse_args():
    parser = argparse.ArgumentParser(description="训练 LightGBM 铺粉质量预测器")
    parser.add_argument("--config", default="configs/quality_config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    feat_dir = Path(cfg["feature"]["save_dir"])
    x_train = np.load(feat_dir / "train_ffused.npy")
    y_train = np.load(feat_dir / "train_targets.npy")
    x_val = np.load(feat_dir / "val_ffused.npy")
    y_val = np.load(feat_dir / "val_targets.npy")

    predictor = PowderQualityPredictor(lgb_params=cfg["quality_predictor"]["lgb_params"])
    predictor.train(x_train, y_train)

    y_val_pred = predictor.predict_matrix(x_val)
    report = evaluate_quality_predictions(y_val, y_val_pred, QUALITY_METRICS)

    for metric in QUALITY_METRICS:
        LOGGER.info("%s -> R2=%.4f RMSE=%.5f", metric, report[metric]["r2"], report[metric]["rmse"])

    save_dir = cfg["quality_predictor"]["save_dir"]
    predictor.save(save_dir)

    report_path = Path(save_dir) / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("模型保存至: %s", save_dir)


if __name__ == "__main__":
    main()
