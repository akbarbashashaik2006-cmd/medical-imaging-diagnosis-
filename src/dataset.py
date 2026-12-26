"""PyTorch datasets for the classifier and the lesion detector (read from the PNG cache)."""
from __future__ import annotations

import json

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src import config as C
from src.dicom_utils import meta_vector

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_model_tensor(gray: np.ndarray, size: int) -> torch.Tensor:
    """uint8 HxW gray -> normalised 3xSxS float tensor (shared by training and inference)."""
    img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    img = np.repeat((img.astype(np.float32) / 255.0)[..., None], 3, axis=2)
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(img.transpose(2, 0, 1).copy())


def load_split(split: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(C.SPLIT_CSV)
    return df if split is None else df[df["split"] == split].reset_index(drop=True)


def _row_meta(row) -> dict:
    return {"age": row.get("age"), "sex": row.get("sex"), "view": row.get("view")}


class ClassifierDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int, train: bool, meta_dropout: float = 0.25):
        self.df = df.reset_index(drop=True)
        self.size = img_size
        self.train = train
        self.meta_dropout = meta_dropout
        self.aug = A.Compose([
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.06, 0.06), rotate=(-8, 8), p=0.7),
            A.RandomBrightnessContrast(0.15, 0.15, p=0.6),
            A.RandomGamma((85, 115), p=0.3),
            A.HorizontalFlip(p=0.5),
        ]) if train else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        gray = cv2.imread(str(C.CACHE_DIR / f"{row.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        if self.aug is not None:
            gray = self.aug(image=gray)["image"]
        x = to_model_tensor(gray, self.size)
        meta = meta_vector(_row_meta(row))
        if self.train and np.random.rand() < self.meta_dropout:
            meta[:] = 0.0  # teach the model to cope with uploads that have no metadata
        return x, torch.from_numpy(meta), int(row.class_id)


class DetectorDataset(Dataset):
    """Images in [0,1] at DET_IMG_SIZE with boxes in pixel xyxy, for torchvision Faster R-CNN."""

    def __init__(self, df: pd.DataFrame, train: bool):
        self.df = df.reset_index(drop=True)
        self.train = train
        self.size = C.DET_IMG_SIZE
        self.aug = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.92, 1.08), translate_percent=(-0.04, 0.04), p=0.5),
            A.RandomBrightnessContrast(0.15, 0.15, p=0.5),
        ], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3)) if train else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        gray = cv2.imread(str(C.CACHE_DIR / f"{row.patientId}.png"), cv2.IMREAD_GRAYSCALE)
        s = self.size / C.ORIG_SIZE
        boxes = [[x * s, y * s, (x + w) * s, (y + h) * s] for x, y, w, h in json.loads(row.boxes)]
        boxes = [[max(0, b[0]), max(0, b[1]), min(self.size, b[2]), min(self.size, b[3])] for b in boxes]
        labels = [1] * len(boxes)
        if self.aug is not None:
            out = self.aug(image=gray, bboxes=boxes, labels=labels)
            gray, boxes, labels = out["image"], list(out["bboxes"]), list(out["labels"])
        img = torch.from_numpy(np.repeat((gray.astype(np.float32) / 255.0)[None], 3, axis=0))
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return img, target
