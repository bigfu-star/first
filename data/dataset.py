"""LPBF 铺粉图像级缺陷分类数据集。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

# 固定类别定义（开题报告约束）
CLASS_NAMES = [
    "normal",
    "scratch",
    "uneven_spread",
    "particle_pileup",
    "interface_blur",
]

DEFAULT_LABEL_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}

REQUIRED_COLUMNS = {
    "image_name",
    "label",
}


@dataclass
class DatasetSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame


class PowderSpreadingDataset(Dataset):
    """读取 `images/ + annotations.csv` 的图像级分类数据集。"""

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
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"annotations.csv 缺少必要字段: {sorted(missing)}")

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

        label_name = str(row["label"])
        label_idx = self.label_map[label_name]

        return {
            "image": image,
            "label": torch.tensor(label_idx, dtype=torch.long),
            "image_name": str(row["image_name"]),
        }
