# SSL/DataAugmentation.py
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Sequence

import torch
from torch import Tensor
import torchvision.transforms.functional as TF
from torchvision.transforms import RandomResizedCrop


# -----------------------------
# Helpers (tensor-safe)
# -----------------------------
def _ensure_chw_float(x: Any) -> Tensor:
    """
    Accepts:
      - torch.Tensor (C,H,W) or (H,W,C)
      - numpy array (H,W,C) or (C,H,W)
    Returns torch.FloatTensor in (C,H,W).
    """
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)

    if x.ndim != 3:
        raise ValueError(f"Expected 3D image tensor/array, got shape={tuple(x.shape)}")

    x = x.to(torch.float32)

    # If HWC, convert to CHW
    # Heuristic: if last dim is small-ish like channels (<= 32), assume HWC
    if x.shape[0] > 32 and x.shape[-1] <= 32:
        x = x.permute(2, 0, 1).contiguous()

    return x


def random_resized_crop_tensor(
    x: Tensor,
    out_size: int,
    scale: tuple[float, float],
    ratio: tuple[float, float] = (3. / 4., 4. / 3.),
) -> Tensor:
    """
    Tensor-safe RandomResizedCrop using torchvision's parameter sampler
    + functional resized_crop (works on Tensor CHW).
    """
    i, j, h, w = RandomResizedCrop.get_params(x, scale=scale, ratio=ratio)
    x = TF.resized_crop(x, i, j, h, w, size=[out_size, out_size], antialias=True)
    return x


def random_horizontal_flip(x: Tensor, p: float = 0.5) -> Tensor:
    if random.random() < p:
        x = TF.hflip(x)
    return x


def random_vertical_flip(x: Tensor, p: float = 0.5) -> Tensor:
    if random.random() < p:
        x = TF.vflip(x)
    return x


def add_gaussian_noise(x: Tensor, p: float = 0.2, sigma_range: tuple[float, float] = (0.0, 0.02)) -> Tensor:
    """
    Adds small Gaussian noise; safe for multispectral tensors.
    Assumes x is already roughly normalized (e.g., mean~0 std~1 or in [0,1]).
    """
    if random.random() < p:
        sigma = random.uniform(*sigma_range)
        if sigma > 0:
            x = x + torch.randn_like(x) * sigma
    return x


def random_erasing(
    x: Tensor,
    p: float = 0.25,
    scale: tuple[float, float] = (0.02, 0.15),
    ratio: tuple[float, float] = (0.3, 3.3),
    value: float = 0.0,
) -> Tensor:
    """
    RandomErasing for CHW tensor without torchvision transform object,
    to avoid PIL-only edge cases.
    """
    if random.random() >= p:
        return x

    C, H, W = x.shape
    area = H * W

    for _ in range(10):
        erase_area = random.uniform(*scale) * area
        erase_ratio = random.uniform(*ratio)

        h = int(round((erase_area * erase_ratio) ** 0.5))
        w = int(round((erase_area / erase_ratio) ** 0.5))

        if 0 < h < H and 0 < w < W:
            top = random.randint(0, H - h)
            left = random.randint(0, W - w)
            x = x.clone()
            x[:, top:top + h, left:left + w] = value
            return x

    return x


# -----------------------------
# DINO Multi-crop augmentation
# -----------------------------
@dataclass
class DINOAugConfig:
    global_crop_size: int = 224
    local_crop_size: int = 96
    global_crops_number: int = 2
    local_crops_number: int = 6

    global_scale: tuple[float, float] = (0.4, 1.0)
    local_scale: tuple[float, float] = (0.05, 0.4)
    ratio: tuple[float, float] = (3. / 4., 4. / 3.)

    hflip_p: float = 0.5
    vflip_p: float = 0.5

    noise_p: float = 0.2
    noise_sigma_range: tuple[float, float] = (0.0, 0.02)

    erasing_p: float = 0.25
    erasing_scale: tuple[float, float] = (0.02, 0.15)
    erasing_ratio: tuple[float, float] = (0.3, 3.3)
    erasing_value: float = 0.0


class DataAugmentationDINO:
    """
    Returns a list of crops (Tensor CHW) for one input image:
      - 2 global crops
      - n local crops

    Designed for multispectral / non-RGB inputs (e.g., 14 channels).
    Keeps augmentations "geometry + mild noise/erasing" (no ColorJitter/solarize).
    """

    def __init__(self, cfg: Optional[DINOAugConfig] = None):
        self.cfg = cfg or DINOAugConfig()

    def _augment_one(self, x: Tensor, out_size: int, scale: tuple[float, float]) -> Tensor:
        x = random_resized_crop_tensor(x, out_size=out_size, scale=scale, ratio=self.cfg.ratio)
        x = random_horizontal_flip(x, p=self.cfg.hflip_p)
        x = random_vertical_flip(x, p=self.cfg.vflip_p)
        x = add_gaussian_noise(x, p=self.cfg.noise_p, sigma_range=self.cfg.noise_sigma_range)
        x = random_erasing(
            x,
            p=self.cfg.erasing_p,
            scale=self.cfg.erasing_scale,
            ratio=self.cfg.erasing_ratio,
            value=self.cfg.erasing_value,
        )
        return x

    def __call__(self, image: Any) -> List[Tensor]:
        x = _ensure_chw_float(image)

        crops: List[Tensor] = []

        # Global crops
        for _ in range(self.cfg.global_crops_number):
            crops.append(self._augment_one(x, out_size=self.cfg.global_crop_size, scale=self.cfg.global_scale))

        # Local crops
        for _ in range(self.cfg.local_crops_number):
            crops.append(self._augment_one(x, out_size=self.cfg.local_crop_size, scale=self.cfg.local_scale))

        return crops


# -----------------------------
# Dataset wrapper for DINO
# -----------------------------
class DinoDataset(torch.utils.data.Dataset):
    """
    Wrap a base dataset that returns either:
      - dict with key "images" -> Tensor/ndarray
      - or directly an image Tensor/ndarray

    Output: list[Tensor] (multi-crop views)
    """

    def __init__(self, base_dataset: torch.utils.data.Dataset, transform: DataAugmentationDINO):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> List[Tensor]:
        sample = self.base_dataset[idx]
        if isinstance(sample, dict):
            img = sample.get("images", None)
            if img is None:
                raise KeyError("Base dataset dict must contain key 'images'.")
        else:
            img = sample

        views = self.transform(img)
        return views