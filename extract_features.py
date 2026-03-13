from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import transforms

from data.dataset import PowderSpreadingDataset
from models.multimodal_predictor import (
    PROCESS_PARAM_NAMES,
    PowderFeatureExtractor,
    extract_features,
    save_param_scaler,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("extract_features")


def parse_args():
    parser = argparse.ArgumentParser(description="提取多模态 Ffused 特征")
    parser.add_argument("--config", default="configs/quality_config.yaml")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    device = "cuda" if torch.cuda.is_available() and cfg["runtime"]["use_gpu"] else "cpu"
    tf = transforms.Compose([transforms.Resize((cfg["data"]["image_size"], cfg["data"]["image_size"])), transforms.ToTensor()])

    ds = PowderSpreadingDataset(
        image_dir=cfg["data"]["image_dir"],
        annotation_csv=cfg["data"]["annotation_csv"],
        split=args.split,
        val_ratio=cfg["data"]["val_ratio"],
        random_state=cfg["runtime"]["seed"],
        transform=tf,
    )
    loader = DataLoader(ds, batch_size=cfg["feature"]["batch_size"], shuffle=False, num_workers=cfg["runtime"]["num_workers"])

    ann = pd.read_csv(cfg["data"]["annotation_csv"])
    scaler = StandardScaler().fit(ann[PROCESS_PARAM_NAMES].values.astype(np.float32))

    extractor = PowderFeatureExtractor(
        cnn_backbone=cfg["feature"]["cnn_backbone"],
        vit_model_name=cfg["feature"]["vit_model_name"],
        vit_checkpoint=cfg["feature"]["vit_checkpoint"],
        vis_out_dim=cfg["feature"]["vis_out_dim"],
        process_out_dim=cfg["feature"]["process_out_dim"],
        fused_dim=cfg["feature"]["fused_dim"],
        use_gating=cfg["feature"]["use_gating"],
    )

    feats, raw_params, targets, names = extract_features(extractor, loader, scaler=scaler, device=device)

    out_dir = Path(cfg["feature"]["save_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{args.split}_ffused.npy", feats)
    np.save(out_dir / f"{args.split}_raw_params.npy", raw_params)
    np.save(out_dir / f"{args.split}_targets.npy", targets)
    pd.DataFrame({"image_name": names}).to_csv(out_dir / f"{args.split}_meta.csv", index=False)

    scaler_path = cfg["feature"]["param_scaler_path"]
    save_param_scaler(scaler, scaler_path)

    LOGGER.info("特征提取完成: split=%s, features=%s", args.split, feats.shape)
    LOGGER.info("参数 scaler 已保存: %s", scaler_path)


if __name__ == "__main__":
    main()
