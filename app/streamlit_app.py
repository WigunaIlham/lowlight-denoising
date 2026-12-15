"""Streamlit demo: denoise a dark, noisy smartphone photo on CPU. Uploads stay in memory."""
import os
from pathlib import Path

import numpy as np
import streamlit as st
import yaml
from PIL import Image

from denoise.inference import denoise_tiled, load_for_inference, to_rgb_uint8
from denoise.models.registry import count_params

TITLE = "Lightweight Deep Learning for Low-Light Smartphone Image Denoising"
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("DENOISE_APP_CONFIG", ROOT / "app" / "config.yaml"))

st.set_page_config(page_title=TITLE, layout="wide")
st.title(TITLE)

cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
ckpt = Path(cfg["ckpt"])
if not ckpt.is_absolute():
    ckpt = ROOT / ckpt

if not ckpt.is_file():
    st.error(
        f"Checkpoint not found: `{ckpt}`.\n\n"
        "Train a model first, e.g. `python scripts/train.py --config configs/b_nafnet.yaml` "
        "(see the README), or point `ckpt` in `app/config.yaml` to an existing `.pt` file."
    )
    st.stop()


@st.cache_resource
def get_model(path: str, name: str, kwargs_items: str):
    return load_for_inference(path, name, yaml.safe_load(kwargs_items))


model = get_model(str(ckpt), cfg["model_name"], yaml.safe_dump(cfg.get("model_kwargs", {})))
st.caption(f"Model: {cfg['model_name']} ({count_params(model):,} parameters), running on CPU.")

upload = st.file_uploader("Upload a dark, noisy photo", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"])
if upload is not None:
    rgb = to_rgb_uint8(Image.open(upload))  # read from memory; never written to disk
    with st.spinner("Denoising on CPU..."):
        out, ms = denoise_tiled(model, rgb)
    st.success(f"Denoised {rgb.shape[1]}x{rgb.shape[0]} image in {ms / 1000:.2f} s (model time, CPU).")

    left, right = st.columns(2)
    left.image(rgb, caption="Original (noisy)", width="stretch")
    right.image(out, caption="Denoised", width="stretch")

    def centre_crop(a: np.ndarray, size: int = 256) -> np.ndarray:
        h, w = a.shape[:2]
        y, x = max(0, (h - size) // 2), max(0, (w - size) // 2)
        return a[y:y + size, x:x + size]

    st.subheader("Centre crop (256x256)")
    zl, zr = st.columns(2)
    zl.image(centre_crop(rgb), caption="Original crop", width="stretch")
    zr.image(centre_crop(out), caption="Denoised crop", width="stretch")
