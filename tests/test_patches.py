import numpy as np
from PIL import Image

from denoise.data.patches import build_patch_cache


def test_patch_count_and_shape(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    n = build_patch_cache([pair_600x520], out, size=256, stride=256)
    assert n == 4  # 2 rows x 2 cols, remainder dropped
    files = sorted((out / "noisy").iterdir())
    assert len(files) == 4
    assert Image.open(files[0]).size == (256, 256)
    assert sorted(f.name for f in files) == sorted(f.name for f in (out / "gt").iterdir())


def test_cache_is_rerunnable(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    build_patch_cache([pair_600x520], out)
    build_patch_cache([pair_600x520], out)
    assert len(list((out / "gt").iterdir())) == 4
    assert len(list((out / "noisy").iterdir())) == 4


def test_noisy_and_gt_patches_come_from_same_location(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    build_patch_cache([pair_600x520], out)
    name = "0001_001_S6_00100_00060_3200_L_256_256.png"
    for sub, src in (("noisy", pair_600x520.noisy), ("gt", pair_600x520.gt)):
        got = np.asarray(Image.open(out / sub / name))
        want = np.asarray(Image.open(src))[256:512, 256:512]
        assert np.array_equal(got, want)


def test_small_stride_gives_overlap(tmp_path, pair_600x520):
    n = build_patch_cache([pair_600x520], tmp_path / "c", size=256, stride=128)
    assert n == 3 * 3  # y and x each in {0, 128, 256}


def test_atomic_writes_leave_no_temp_files(tmp_path, pair_600x520):
    out = tmp_path / "cache"
    build_patch_cache([pair_600x520], out)
    build_patch_cache([pair_600x520], out)
    for sub in ("noisy", "gt"):
        names = [f.name for f in (out / sub).iterdir()]
        assert len(names) == 4 and all(n.endswith(".png") and not n.startswith(".") for n in names)


def test_parallel_workers_match_serial(tmp_path, pair_600x520):
    from dataclasses import replace

    folder2 = pair_600x520.noisy.parent.with_name("0002_002_S6_00100_00060_3200_N")
    folder2.mkdir()
    for f in (pair_600x520.noisy, pair_600x520.gt):
        (folder2 / f.name).write_bytes(f.read_bytes())
    pair2 = replace(pair_600x520, noisy=folder2 / pair_600x520.noisy.name, gt=folder2 / pair_600x520.gt.name)
    serial = build_patch_cache([pair_600x520, pair2], tmp_path / "s")
    parallel = build_patch_cache([pair_600x520, pair2], tmp_path / "p", workers=2)
    assert serial == parallel == 8
    for sub in ("noisy", "gt"):
        s_files = sorted((tmp_path / "s" / sub).iterdir())
        p_files = sorted((tmp_path / "p" / sub).iterdir())
        assert [f.name for f in s_files] == [f.name for f in p_files]
        assert all(a.read_bytes() == b.read_bytes() for a, b in zip(s_files, p_files))
