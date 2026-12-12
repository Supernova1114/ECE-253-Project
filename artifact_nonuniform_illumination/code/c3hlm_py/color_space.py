"""Color space conversions and intensity adjustments aligned with MATLAB conventions."""

from __future__ import annotations

import numpy as np

# Exact MATLAB rgb2gray coefficients (ITU-R BT.601)
_RGB2GRAY_WEIGHTS = np.array(
    [0.298936021293775, 0.587043074451121, 0.114020904255104],
    dtype=np.float64,
)

# ICC sRGB (D65) -> XYZ (D50 PCS via Bradford chromatic adaptation), matching MATLAB makecform('srgb2lab')
_M_SRGB_TO_XYZ_D50 = np.array(
    [
        [0.4360747, 0.3850649, 0.1430804],
        [0.2225045, 0.7168786, 0.0606169],
        [0.0139322, 0.0971045, 0.7141733],
    ],
    dtype=np.float64,
)
_M_XYZ_D50_TO_SRGB = np.linalg.inv(_M_SRGB_TO_XYZ_D50)
_D50_WHITE = np.array([0.96422, 1.0, 0.82521], dtype=np.float64)

_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


def rgb2gray_matlab(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image in [0, 1] (or 2D gray) to MATLAB-equivalent grayscale float64."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 3:
        return (
            arr[..., 0] * _RGB2GRAY_WEIGHTS[0]
            + arr[..., 1] * _RGB2GRAY_WEIGHTS[1]
            + arr[..., 2] * _RGB2GRAY_WEIGHTS[2]
        )
    raise ValueError(f"Expected 2D or (H, W, 3) array, got shape {arr.shape}")


def srgb2lab_icc(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB values in [0, 1] to CIE Lab (ICC D50 white point), matching MATLAB makecform('srgb2lab')."""
    srgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    if srgb.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {srgb.shape}")

    linear = np.empty_like(srgb)
    mask = srgb <= 0.04045
    linear[mask] = srgb[mask] / 12.92
    linear[~mask] = ((srgb[~mask] + 0.055) / 1.055) ** 2.4

    xyz_norm = (linear @ _M_SRGB_TO_XYZ_D50.T) / _D50_WHITE
    f = np.empty_like(xyz_norm)
    above = xyz_norm > _LAB_EPS
    f[above] = np.cbrt(xyz_norm[above])
    f[~above] = (_LAB_KAPPA * xyz_norm[~above] + 16.0) / 116.0

    fx = f[..., 0]
    fy = f[..., 1]
    fz = f[..., 2]

    lab = np.empty_like(srgb)
    lab[..., 0] = 116.0 * fy - 16.0
    lab[..., 1] = 500.0 * (fx - fy)
    lab[..., 2] = 200.0 * (fy - fz)
    return lab


def lab2srgb_icc(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (ICC D50 white point) back to sRGB in [0, 1], matching MATLAB makecform('lab2srgb')."""
    lab_arr = np.asarray(lab, dtype=np.float64)
    if lab_arr.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {lab_arr.shape}")

    L = lab_arr[..., 0]
    a = lab_arr[..., 1]
    b = lab_arr[..., 2]

    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    fx3 = fx ** 3
    fz3 = fz ** 3

    xr = np.where(fx3 > _LAB_EPS, fx3, (116.0 * fx - 16.0) / _LAB_KAPPA)
    yr = np.where(L > _LAB_KAPPA * _LAB_EPS, ((L + 16.0) / 116.0) ** 3, L / _LAB_KAPPA)
    zr = np.where(fz3 > _LAB_EPS, fz3, (116.0 * fz - 16.0) / _LAB_KAPPA)

    xyz = np.stack((xr, yr, zr), axis=-1) * _D50_WHITE
    linear = np.clip(xyz @ _M_XYZ_D50_TO_SRGB.T, 0.0, 1.0)

    srgb = np.empty_like(linear)
    mask = linear <= 0.0031308
    srgb[mask] = 12.92 * linear[mask]
    srgb[~mask] = 1.055 * (linear[~mask] ** (1.0 / 2.4)) - 0.055
    return np.clip(srgb, 0.0, 1.0)


def imadjust_matlab(img: np.ndarray, tol: tuple[float, float] = (0.01, 0.99)) -> np.ndarray:
    """Match MATLAB 1-argument imadjust(img): stretchlim with 256-bin imhist & [0.01, 0.99] saturation."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()

    # MATLAB imhist maps double [0, 1] into 256 bins centered at k/255 via round(x * 255)
    bins = np.clip(np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.int32), 0, 255).ravel()
    hist = np.bincount(bins, minlength=256)
    total = float(hist.sum())
    if total <= 0.0:
        return np.clip(arr, 0.0, 1.0)

    cdf = np.cumsum(hist, dtype=np.float64) / total
    low_idx = int(np.argmax(cdf > tol[0]))
    high_idx = int(np.argmax(cdf >= tol[1]))

    if low_idx >= high_idx:
        low_val = 0.0
        high_val = 1.0
    else:
        low_val = low_idx / 255.0
        high_val = high_idx / 255.0

    return np.clip((arr - low_val) / (high_val - low_val), 0.0, 1.0)
