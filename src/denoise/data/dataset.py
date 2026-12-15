"""Torch datasets: training/validation patch caches and SIDD validation blocks."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset


def _to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB image -> float32 (3, H, W) in [0, 1]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)


def _flip_rot(t: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    t = torch.rot90(t, k, dims=(1, 2))
    return torch.flip(t, dims=(2,)) if flip else t


def list_patch_names(patch_dir: str | Path) -> list[str]:
    """Sorted names of `*.png` files in `patch_dir/noisy` that have a matching `gt` file.

    Raises ValueError (naming the directory) when there are none.
    """
    root = Path(patch_dir)
    noisy_dir, gt_dir = root / "noisy", root / "gt"
    names = (
        sorted(p.name for p in noisy_dir.iterdir() if p.suffix.lower() == ".png" and (gt_dir / p.name).is_file())
        if noisy_dir.is_dir()
        else []
    )
    if not names:
        raise ValueError(f"no .png patch pairs found in {root}")
    return names


class PatchDataset(Dataset):
    """Aligned (noisy, gt) patches from `patch_dir/{noisy,gt}`.

    augment=True: random `crop` window + the same random 8-way flip/rot90 on both.
    augment=False: deterministic center crop of size `crop`, no flips.
    """

    def __init__(self, patch_dir: str, crop: int = 128, augment: bool = True):
        self.root = Path(patch_dir)
        self.names = list_patch_names(self.root)
        self.crop = crop
        self.augment = augment

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.names[idx]
        with Image.open(self.root / "noisy" / name) as a, Image.open(self.root / "gt" / name) as b:
            noisy, gt = _to_tensor(a), _to_tensor(b)
        _, h, w = noisy.shape
        c = self.crop
        if c > h or c > w:
            raise ValueError(f"crop {c} is larger than patch {h}x{w} ({name})")
        if self.augment:
            y, x = random.randint(0, h - c), random.randint(0, w - c)
        else:
            y, x = (h - c) // 2, (w - c) // 2
        noisy, gt = noisy[:, y : y + c, x : x + c], gt[:, y : y + c, x : x + c]
        if self.augment:
            k, flip = random.randint(0, 3), random.random() < 0.5
            noisy, gt = _flip_rot(noisy, k, flip), _flip_rot(gt, k, flip)
        return noisy.contiguous(), gt.contiguous()


def _load_blocks(path: str, key: str) -> np.ndarray:
    mat = loadmat(path)
    if key not in mat:
        available = [k for k in mat if not k.startswith("__")]
        raise KeyError(f"key '{key}' not found in {path}; available keys: {available}")
    arr = mat[key]
    if arr.ndim != 5 or arr.shape[-1] != 3:
        raise ValueError(f"expected shape (N, M, H, W, 3) for '{key}', got {arr.shape}")
    return arr


class ValBlocksDataset(Dataset):
    """SIDD Validation blocks (the TEST set): (40, 32, 256, 256, 3) uint8 -> 1280 items."""

    def __init__(self, noisy_mat: str, gt_mat: str):
        noisy = _load_blocks(noisy_mat, "ValidationNoisyBlocksSrgb")
        gt = _load_blocks(gt_mat, "ValidationGtBlocksSrgb")
        if noisy.shape != gt.shape:
            raise ValueError(f"noisy {noisy.shape} and gt {gt.shape} shapes differ")
        self.noisy = noisy.reshape(-1, *noisy.shape[2:])
        self.gt = gt.reshape(-1, *gt.shape[2:])

    def __len__(self) -> int:
        return len(self.noisy)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        def conv(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(a.copy()).permute(2, 0, 1).float().div_(255.0)

        return conv(self.noisy[idx]), conv(self.gt[idx])
