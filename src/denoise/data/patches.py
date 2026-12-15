"""Cut full-size SIDD pairs into aligned PNG patches on disk."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image

from denoise.data.sidd import Pair


def _save_atomic(img: Image.Image, path: Path) -> None:
    """Save as PNG via a temp file in the same directory, then os.replace."""
    tmp = path.with_name(f".{path.name}.tmp")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _cut_pair(pair: Pair, out_dir: Path, size: int, stride: int) -> int:
    """Write all patches of one pair; return its patch-pair count."""
    folder = pair.noisy.parent.name
    count = 0
    with Image.open(pair.noisy) as noisy_img, Image.open(pair.gt) as gt_img:
        noisy_img, gt_img = noisy_img.convert("RGB"), gt_img.convert("RGB")
        if noisy_img.size != gt_img.size:
            raise ValueError(f"size mismatch in {folder}: {noisy_img.size} vs {gt_img.size}")
        w, h = noisy_img.size
        for y in range(0, h - size + 1, stride):
            for x in range(0, w - size + 1, stride):
                name = f"{folder}_{y}_{x}.png"
                n_path, g_path = out_dir / "noisy" / name, out_dir / "gt" / name
                if not (n_path.exists() and g_path.exists()):
                    box = (x, y, x + size, y + size)
                    _save_atomic(noisy_img.crop(box), n_path)
                    _save_atomic(gt_img.crop(box), g_path)
                count += 1
    return count


def build_patch_cache(
    pairs: list[Pair], out_dir: Path, size: int = 256, stride: int = 256, workers: int = 1
) -> int:
    """Write `out_dir/{noisy,gt}/<folder>_<y>_<x>.png` and return the patch-pair count.

    Only full `size`x`size` windows are kept (remainders at the border are dropped).
    Patches that already exist (both files) are not rewritten, so the call is re-runnable.
    `workers` > 1 cuts pairs in parallel processes.
    """
    out_dir = Path(out_dir)
    (out_dir / "noisy").mkdir(parents=True, exist_ok=True)
    (out_dir / "gt").mkdir(parents=True, exist_ok=True)
    cut = partial(_cut_pair, out_dir=out_dir, size=size, stride=stride)
    if workers <= 1 or len(pairs) <= 1:
        return sum(map(cut, pairs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(cut, pairs))
