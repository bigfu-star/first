"""LPBF 数据集：兼容图像分类与多模态质量预测。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = ["normal", "scratch", "uneven_spread", "particle_pileup", "interface_blur"]
DEFAULT_LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

PROCESS_PARAM_NAMES = ["spread_speed", "layer_thickness", "powder_flow"]
QUALITY_TARGET_NAMES = ["surface_flatness", "interface_error", "defect_density"]

REQUIRED_BASE_COLUMNS = {"image_name"}


@dataclass
class DatasetSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame


class PowderSpreadingDataset(Dataset):
    def __init__(
        self,
        image_dir: str,
        annotation_csv: str,
        split: str = "train",
        val_ratio: float = 0.2,
        random_state: int = 42,
        transform=None,
        label_map: Optional[Dict[str, int]] = None,
    ):
        if split not in {"train", "val"}:
            raise ValueError("split 仅支持 train/val")

        self.image_dir = Path(image_dir)
        self.annotation_csv = Path(annotation_csv)
        self.transform = transform
        self.split = split
        self.label_map = label_map or DEFAULT_LABEL_MAP

        if not self.image_dir.exists():
            raise FileNotFoundError(f"image_dir 不存在: {self.image_dir}")
        if not self.annotation_csv.exists():
            raise FileNotFoundError(f"annotation_csv 不存在: {self.annotation_csv}")

        df = pd.read_csv(self.annotation_csv)
        missing = REQUIRED_BASE_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"annotations.csv 缺少必要字段: {sorted(missing)}")

        if "label" in df.columns:
            unknown = sorted(set(df["label"].astype(str).unique()) - set(self.label_map.keys()))
            if unknown:
                raise ValueError(f"发现未定义标签: {unknown}，允许标签: {list(self.label_map.keys())}")

        split_data = self._split_df(df, val_ratio=val_ratio, random_state=random_state)
        self.df = split_data.train_df if split == "train" else split_data.val_df

    @staticmethod
    def _split_df(df: pd.DataFrame, val_ratio: float, random_state: int) -> DatasetSplit:
        val_df = df.sample(frac=val_ratio, random_state=random_state)
        train_df = df.drop(val_df.index)
        return DatasetSplit(train_df.reset_index(drop=True), val_df.reset_index(drop=True))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.image_dir / str(row["image_name"])
        if not img_path.exists():
            raise FileNotFoundError(f"图像不存在: {img_path}")

        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        output = {
            "image": image,
            "image_name": str(row["image_name"]),
        }

        if "label" in row.index:
            output["label"] = torch.tensor(self.label_map[str(row["label"])], dtype=torch.long)

        if all(name in row.index for name in PROCESS_PARAM_NAMES):
            output["process_params"] = torch.tensor([float(row[n]) for n in PROCESS_PARAM_NAMES], dtype=torch.float32)

        if all(name in row.index for name in QUALITY_TARGET_NAMES):
            output["quality_targets"] = torch.tensor([float(row[n]) for n in QUALITY_TARGET_NAMES], dtype=torch.float32)

        return output
