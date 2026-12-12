"""Python port of Grayscale_remapping.m: quantile clipping and global-max scaling."""

from __future__ import annotations

import numpy as np


def grayscale_remapping(
    image: np.ndarray,
    sat_level: float = 0.001,
    channels: tuple[int, ...] = (0, 1, 2),
) -> np.ndarray:
    """Quantile-based histogram contrast stretching matching Grayscale_remapping.m.

    Parameters
    ----------
    image : np.ndarray
        Float RGB image of shape (H, W, 3) typically in [0, 1].
    sat_level : float
        Symmetric quantile clipping fraction (default 0.001, matching Grayscale_remapping.m).
    channels : tuple[int, ...]
        Which channels to remap. Passing only the dominant channel saves 2/3 of the quantile
        calls when non-dominant channels are immediately discarded in CCCBLSHL.m lines 29-41.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) array, got shape {img.shape}")

    max_1 = float(np.max(img))
    out = img.copy()

    q_pair = [sat_level, 1.0 - sat_level]
    for ch in channels:
        flat = img[:, :, ch].ravel()
        # MATLAB's quantile() uses Hazen plotting positions ((i - 0.5) / n)
        q_low, q_high = np.quantile(flat, q_pair, method="hazen")
        clipped = np.clip(flat, q_low, q_high)
        pmin = float(clipped.min())
        pmax = float(clipped.max())
        denom = pmax - pmin
        if denom > 0.0:
            stretched = (clipped - pmin) / denom * max_1
        else:
            stretched = np.zeros_like(clipped)
        out[:, :, ch] = stretched.reshape(img.shape[0], img.shape[1])

    return out
