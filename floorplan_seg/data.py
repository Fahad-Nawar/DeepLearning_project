"""PyTorch dataset over the prepared CubiCasa5K samples."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .prepare import load_sample, read_index
from .svg_labels import CLASSES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(image: np.ndarray) -> torch.Tensor:
    """RGB uint8 (H, W, 3) -> normalized float tensor (3, H, W)."""
    x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def _pad_to(image, mask, h, w):
    ph, pw = max(0, h - image.shape[0]), max(0, w - image.shape[1])
    if ph or pw:
        image = cv2.copyMakeBorder(image, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    return image, mask


def augment(image: np.ndarray, mask: np.ndarray, rng: random.Random):
    """Geometric and photometric augmentation that keeps a floor plan a valid floor plan."""
    k = rng.randrange(4)                     # plans have no "up": any 90-degree rotation is valid
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]
    image = np.ascontiguousarray(image)
    mask = np.ascontiguousarray(mask)
    if rng.random() < 0.3:                   # colourful plans vs black-and-white plans
        g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if rng.random() < 0.5:                   # scan contrast and brightness
        alpha = rng.uniform(0.75, 1.25)
        beta = rng.uniform(-25, 25)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        image = cv2.GaussianBlur(image, (3, 3), 0)
    return image, mask


class FloorPlanDataset(Dataset):
    """Training mode returns random ``crop`` x ``crop`` patches; eval mode returns whole floors.

    Each item is (image tensor 3xHxW, class mask LongTensor HxW, sample name).
    """

    def __init__(self, processed_dir: str | Path, split: str, crop: int = 512,
                 train: bool = True, limit: int | None = None, seed: int = 0):
        self.dir = Path(processed_dir)
        self.split = split
        self.rows = [r for r in read_index(self.dir) if r["split"] == split]
        if limit:
            self.rows = self.rows[:limit]
        self.crop = crop
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        image, mask, _ = load_sample(self.dir, self.split, row["sample"])
        if self.train:
            image, mask = _pad_to(image, mask, self.crop, self.crop)
            h, w = mask.shape
            y = self.rng.randrange(h - self.crop + 1)
            x = self.rng.randrange(w - self.crop + 1)
            image = image[y:y + self.crop, x:x + self.crop]
            mask = mask[y:y + self.crop, x:x + self.crop]
            image, mask = augment(image, mask, self.rng)
        return normalize(image), torch.from_numpy(mask.astype(np.int64)), row["sample"]


def class_pixel_frequencies(processed_dir: str | Path, split: str = "train",
                            cache: bool = True) -> np.ndarray:
    """Fraction of pixels of each class over a split (cached in class_freq_<split>.json)."""
    processed_dir = Path(processed_dir)
    cache_file = processed_dir / f"class_freq_{split}.json"
    if cache and cache_file.exists():
        return np.array(json.loads(cache_file.read_text())["freq"])
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    for r in read_index(processed_dir):
        if r["split"] != split:
            continue
        m = cv2.imread(str(processed_dir / split / f"{r['sample']}_mask.png"), cv2.IMREAD_UNCHANGED)
        counts += np.bincount(m.ravel(), minlength=len(CLASSES))[: len(CLASSES)]
    freq = counts / counts.sum()
    if cache:
        cache_file.write_text(json.dumps({"classes": CLASSES, "freq": freq.tolist()}))
    return freq


def class_weights(freq: np.ndarray, max_weight: float = 10.0) -> torch.Tensor:
    """Median-frequency balancing, clipped so rare classes do not dominate the loss."""
    w = np.median(freq) / np.maximum(freq, 1e-8)
    return torch.tensor(np.clip(w, 0.1, max_weight), dtype=torch.float32)
