"""Image loading, MATLAB-compatible bicubic resizing, and PNG saving utilities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


class NonRGBImageError(ValueError):
    """Raised when an input image is not a 3-channel RGB image."""


def load_rgb_image(path: str | Path, apply_exif: bool = False) -> np.ndarray:
    """Load an image file as uint8 (H, W, 3).

    MATLAB imread ignores EXIF orientation tags by default, so apply_exif defaults to False.
    Raises NonRGBImageError for grayscale or non-3-channel images (matching c3hlm_main.m).
    """
    with Image.open(path) as img:
        if apply_exif:
            img = ImageOps.exif_transpose(img)
        if img.mode == "RGB":
            return np.asarray(img, dtype=np.uint8)
        if img.mode in ("P", "RGBA", "RGBa", "RGBX", "YCbCr", "CMYK"):
            # Note: MATLAB imread returns (H,W,3) for RGB JPEGs/PNGs; reject grayscale ('L','1','I','F')
            arr = np.asarray(img)
            if arr.ndim == 2:
                raise NonRGBImageError(f"Image is 2D ({img.mode}), expected 3-channel RGB: {path}")
            if arr.ndim == 3 and arr.shape[2] == 3:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
            raise NonRGBImageError(f"Image has {arr.shape[2]} channels ({img.mode}), expected 3-channel RGB: {path}")
        raise NonRGBImageError(f"Image mode '{img.mode}' is not 3-channel RGB: {path}")


def matlab_imresize_size(orig_h: int, orig_w: int, max_size: int) -> tuple[int, int]:
    """Compute target (H, W) matching MATLAB imresize(I, max_size / max(size(I, 1:2)))."""
    if max_size <= 0 or max(orig_h, orig_w) <= max_size:
        return (orig_h, orig_w)
    scale = max_size / float(max(orig_h, orig_w))
    new_h = max(1, int(math.ceil(orig_h * scale)))
    new_w = max(1, int(math.ceil(orig_w * scale)))
    return (new_h, new_w)


def resize_bicubic_uint8(img_u8: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bicubic resize uint8 RGB (H, W, 3) to target_hw = (target_h, target_w)."""
    th, tw = target_hw
    if img_u8.shape[0] == th and img_u8.shape[1] == tw:
        return img_u8
    pil_img = Image.fromarray(img_u8, mode="RGB")
    resized = pil_img.resize((tw, th), resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.uint8)


def resize_bicubic_float(img_f: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bicubic resize float RGB (H, W, 3) in [0, 1] channel-by-channel using Pillow 'F' mode."""
    th, tw = target_hw
    arr = np.asarray(img_f, dtype=np.float32)
    if arr.shape[0] == th and arr.shape[1] == tw:
        return np.clip(arr.astype(np.float64), 0.0, 1.0)
    out = np.empty((th, tw, 3), dtype=np.float64)
    for c in range(3):
        ch_pil = Image.fromarray(arr[:, :, c], mode="F")
        ch_res = ch_pil.resize((tw, th), resample=Image.Resampling.BICUBIC)
        out[:, :, c] = np.asarray(ch_res, dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def save_png_from_float(path: str | Path, img_f: np.ndarray) -> None:
    """Clip real float [0, 1] RGB array, quantize to uint8 via round-to-nearest, and save as PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = np.clip(np.real(img_f), 0.0, 1.0)
    u8 = np.rint(clean * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, format="PNG")


def save_png(path: str | Path, img: np.ndarray) -> None:
    """Save either uint8 [0, 255] or float [0, 1] RGB array as lossless PNG."""
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    else:
        save_png_from_float(path, arr)
