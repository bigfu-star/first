from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from data.dataset import CLASS_NAMES, PowderSpreadingDataset
from models.powder_vit import PowderVisionNet
from utils.gradcam_utils import GradCAM, save_cam_overlay
from utils.metrics import classification_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("train_vit")


def parse_args():
    parser = argparse.ArgumentParser(description="训练 LPBF 铺粉缺陷识别 PowderVisionNet")
    parser.add_argument("--config", type=str, default="configs/vit_config.yaml", help="配置文件路径")
    return parser.parse_args()


def build_transforms(image_size: int):
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
        ]
    )
    val_tf = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    return train_tf, val_tf


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Dict:
    model.eval()
    y_true, y_pred = [], []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())

    return classification_metrics(y_true, y_pred)


def export_gradcam_example(model: PowderVisionNet, val_loader: DataLoader, device: str, save_dir: Path):
    """导出一张 Grad-CAM 示例图，便于快速检查模型关注区域。"""
    model.eval()
    batch = next(iter(val_loader), None)
    if batch is None:
        LOGGER.warning("验证集为空，跳过 Grad-CAM 导出")
        return

    image = batch["image"][0:1].to(device)
    raw_image = batch["image"][0].cpu()
    image_name = batch["image_name"][0]

    # 目标层选择：最后一个 stage 的最后一个 core block
    target_layer = model.stages[-1].blocks[-1]
    gradcam = GradCAM(model, target_layer=target_layer)
    cam = gradcam.generate(image)

    save_path = save_dir / f"gradcam_{Path(image_name).stem}.png"
    save_cam_overlay(raw_image, cam, str(save_path))
    gradcam.remove_hooks()
    LOGGER.info("已导出 Grad-CAM 示例图: %s", save_path)


def main():
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() and cfg["train"]["use_gpu"] else "cpu"

    seed = int(cfg["train"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    LOGGER.info("训练设备: %s", device)

    train_tf, val_tf = build_transforms(int(cfg["data"]["image_size"]))
    train_ds = PowderSpreadingDataset(
        image_dir=cfg["data"]["image_dir"],
        annotation_csv=cfg["data"]["annotation_csv"],
        split="train",
        val_ratio=float(cfg["data"]["val_ratio"]),
        random_state=seed,
        transform=train_tf,
    )
    val_ds = PowderSpreadingDataset(
        image_dir=cfg["data"]["image_dir"],
        annotation_csv=cfg["data"]["annotation_csv"],
        split="val",
        val_ratio=float(cfg["data"]["val_ratio"]),
        random_state=seed,
        transform=val_tf,
        label_map=train_ds.label_map,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=(device == "cuda"),
    )

    model = PowderVisionNet(
        model_name=cfg["model"]["model_name"],
        num_classes=len(CLASS_NAMES),
        drop_rate=float(cfg["model"]["drop_rate"]),
        drop_path_rate=float(cfg["model"]["drop_path_rate"]),
        use_multi_scale=bool(cfg["model"]["use_multi_scale"]),
        shuffle_groups=int(cfg["model"]["shuffle_groups"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()

    save_dir = Path(cfg["train"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    epochs = int(cfg["train"]["epochs"])

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / max(len(train_ds), 1)
        val_metrics = evaluate(model, val_loader, device)

        LOGGER.info(
            "Epoch [%d/%d] loss=%.4f val_acc=%.4f val_macro_f1=%.4f",
            epoch + 1,
            epochs,
            train_loss,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
        )
        LOGGER.info("Val Confusion Matrix:\n%s", val_metrics["confusion_matrix"])

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = float(val_metrics["macro_f1"])
            checkpoint = {
                "model": model.state_dict(),
                "class_names": CLASS_NAMES,
                "label_map": train_ds.label_map,
                "config": cfg,
                "best_macro_f1": best_f1,
            }
            torch.save(checkpoint, save_dir / "best.pt")
            LOGGER.info("保存 best checkpoint: %s", save_dir / "best.pt")

    if bool(cfg.get("gradcam", {}).get("export_example", True)):
        export_gradcam_example(model, val_loader, device, save_dir=save_dir)


if __name__ == "__main__":
    main()
