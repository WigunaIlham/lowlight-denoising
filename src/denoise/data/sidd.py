"""SIDD-Small (sRGB) pair discovery and scene-level train/val split."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pair:
    noisy: Path
    gt: Path
    scene: int
    phone: str
    iso: int
    brightness: str


def _parse_folder(name: str) -> tuple[int, str, int, str] | None:
    """Parse `<instance>_<scene>_<phone>_<iso>_<shutter>_<temp>_<brightness>`."""
    parts = name.split("_")
    if len(parts) != 7:
        return None
    try:
        scene, iso = int(parts[1]), int(parts[3])
    except ValueError:
        return None
    return scene, parts[2], iso, parts[6]


def find_pairs(root: str | Path) -> list[Pair]:
    """Find NOISY/GT sRGB pairs under `root`, sorted by folder name.

    Folders with unparseable names, or without a matching GT file, are skipped.
    """
    pairs: list[Pair] = []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        meta = _parse_folder(folder.name)
        if meta is None:
            continue
        scene, phone, iso, brightness = meta
        for noisy in sorted(folder.glob("NOISY_SRGB_*.PNG")):
            gt = folder / noisy.name.replace("NOISY_SRGB_", "GT_SRGB_", 1)
            if gt.is_file():
                pairs.append(Pair(noisy, gt, scene, phone, iso, brightness))
    return pairs


def split_by_scene(
    pairs: list[Pair], val_frac: float = 0.1, seed: int = 42
) -> tuple[list[Pair], list[Pair]]:
    """Split into (train, val) by whole scenes so no scene appears in both.

    Scenes are drawn in a seeded random order into val until at least
    `val_frac` of the pairs are in val.
    """
    scenes = sorted({p.scene for p in pairs})
    random.Random(seed).shuffle(scenes)
    target = val_frac * len(pairs)
    counts = {s: sum(p.scene == s for p in pairs) for s in scenes}
    val_scenes: set[int] = set()
    n_val = 0
    for s in scenes:
        if n_val >= target:
            break
        val_scenes.add(s)
        n_val += counts[s]
    train = [p for p in pairs if p.scene not in val_scenes]
    val = [p for p in pairs if p.scene in val_scenes]
    return train, val
