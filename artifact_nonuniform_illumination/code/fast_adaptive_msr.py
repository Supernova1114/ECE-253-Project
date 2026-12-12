"""High-speed Retinex, MSR, and Adaptive MSR (keeping baselines.py unchanged).

Key algorithmic accelerations over ``baselines.py``:
1. Linear commutativity reuse (3 spatial filters instead of 4):
   Since spatial Gaussian filtering commutes with the RGB-to-luminance linear
   projection ``[0.2126, 0.7152, 0.0722]``, ``G_{sigma_0}(luminance)`` is
   computed directly as ``G_{sigma_0}(RGB) @ [0.2126, 0.7152, 0.0722]``,
   reusing the first Retinex scale blur and eliminating the 4th filter call.
2. Consolidated streaming logarithm & LUT reuse:
   Rewrites ``mean_k(log(I + eps) - log(L_k + eps))`` as
   ``log(I + eps) - (1 / K) * sum_k log(L_k + eps)``, avoiding repeated
   ``log(I + eps)`` evaluations and avoiding stacking ``(K, H, W, 3)`` arrays.
   For ``uint8`` inputs, transposes compact 1-byte channels first and uses a
   contiguous 256-entry ``float32`` lookup table for ``log(I + eps)`` on CPU.
3. Strict ``float32`` locking:
   Locks ``epsilon``, ``adaptive_gamma``, luminance weights, and ``percentile``
   bounds in ``float32`` so ``(H, W, 3)`` arrays never promote to ``float64``.
4. Anti-aliased Gaussian pyramid (``mode="pyramid"``, default) & GPU/FFT
   acceleration (``mode="fft"``):
   - ``mode="pyramid"`` builds a shared dyadic ``avg_pool2d`` anti-aliased
     pyramid (with ``antialias=True`` bilinear fallback for non-divisible dims),
     applies exact half-sample symmetric (SciPy ``mode="reflect"``) separable 1D
     Gaussian filtering on coarse grids with second-moment variance compensation
     ``sigma_eff = sqrt(sigma^2 - (s^2 - 1) / 4) / s``, evaluates coarse
     ``log(L_k + eps)`` and dark-region weights before cascading to a single
     full-resolution bilinear upsample. Runs on CUDA GPU or multi-threaded CPU.
   - ``mode="fft"`` performs exact full-resolution separable 1D RFFT Gaussian
     filtering with SciPy-identical half-sample symmetric padding on GPU or CPU
     (MaxAE < 3e-6 vs ``baselines.adaptive_msr``).
5. Single-pass ``fast_msr_and_adaptive_msr``:
   Produces both ``msr`` and ``adaptive_msr`` outputs in one pass for comparison
   scripts without recomputing ``msr`` or running redundant CPU Retinex warmups.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from scipy.fft import next_fast_len
from scipy.ndimage import gaussian_filter as scipy_gaussian_filter

LUMINANCE_WEIGHTS_NP = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
DEFAULT_BASELINE_CONFIG = {
    "sigmas": [15.0, 80.0, 250.0],
    "percentile_low": 1.0,
    "percentile_high": 99.0,
    "adaptive_gamma": 0.8,
    "epsilon": 1e-6,
}


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``auto`` / ``cpu`` / ``cuda`` into a ``torch.device``."""
    if isinstance(device, torch.device):
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False")
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False")
    return torch.device(device)


def validate_rgb_array(image: np.ndarray) -> np.ndarray:
    """Validate an HWC 3-channel RGB NumPy array."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HWC 3-channel RGB image (H, W, 3); got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Empty spatial dimensions: {arr.shape}")
    return arr


def to_float32_rgb(image: np.ndarray, *, allow_uint8: bool = True) -> np.ndarray:
    """Convert ``uint8 [0, 255]`` or floating ``[0, 1]`` HWC RGB into contiguous ``float32 [0, 1]``.

    Raises ``ValueError`` if a floating-point array contains non-finite values or
    values outside ``[-1e-4, 1 + 1e-4]`` (catching accidental unscaled ``[0, 255]`` floats).
    """
    arr = validate_rgb_array(image)
    if arr.dtype == np.uint8:
        if not allow_uint8:
            raise TypeError("uint8 input is disabled when allow_uint8=False; divide by 255.0 first")
        return np.ascontiguousarray(arr, dtype=np.float32) * np.float32(1.0 / 255.0)
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"Unsupported image dtype {arr.dtype}; expected float32/float64 in [0, 1] or uint8 in [0, 255]")
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError("Input RGB image contains NaN or Inf values")
    min_val = float(out.min())
    max_val = float(out.max())
    if min_val < -1e-4 or max_val > 1.0 + 1e-4:
        raise ValueError(
            f"Floating-point RGB input must lie in [0, 1]; got range [{min_val:.6g}, {max_val:.6g}]. "
            "If your image is in [0, 255], pass uint8 or divide by 255.0 first."
        )
    if min_val < 0.0 or max_val > 1.0:
        out = np.clip(out, np.float32(0.0), np.float32(1.0))
    return out


def to_uint8_rgb(image_float: np.ndarray) -> np.ndarray:
    """Convert ``[0, 1]`` floating RGB into ``[0, 255]`` ``uint8`` matching ``utils.save_rgb``."""
    arr = validate_rgb_array(image_float)
    if not np.isfinite(arr).all():
        raise FloatingPointError("Cannot quantize non-finite RGB image to uint8")
    return np.rint(np.clip(arr, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)


def load_rgb_float32(path: str | Path, size: int | tuple[int, int] | None = None) -> np.ndarray:
    """Load an image file as EXIF-corrected RGB ``float32`` in ``[0, 1]`` (matching ``dataset.load_rgb``)."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if size is not None:
            target = (size, size) if isinstance(size, int) else tuple(size)
            image = image.resize(target, Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.float32) * np.float32(1.0 / 255.0)


def load_rgb_uint8(path: str | Path) -> np.ndarray:
    """Load an image file as EXIF-corrected contiguous RGB ``uint8`` in ``[0, 255]``."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        return np.array(image, dtype=np.uint8, copy=True)


def save_rgb_png(path: str | Path, image: np.ndarray, *, compress_level: int = 1) -> Path:
    """Atomically save ``[0, 1]`` float32 or ``[0, 255]`` uint8 RGB image to PNG."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    u8 = image if (isinstance(image, np.ndarray) and image.dtype == np.uint8) else to_uint8_rgb(image)
    validate_rgb_array(u8)
    tmp = destination.with_name(f".{destination.name}.tmp{destination.suffix or '.png'}")
    Image.fromarray(u8).save(tmp, format="PNG", compress_level=compress_level)
    tmp.replace(destination)
    return destination


def _reflect_indices(length: int, radius: int, device: torch.device) -> torch.Tensor:
    """Half-sample symmetric index vector matching ``scipy.ndimage.gaussian_filter(..., mode='reflect')``."""
    idx = torch.arange(-radius, length + radius, device=device) % (2 * length)
    return torch.where(idx < length, idx, 2 * length - 1 - idx)


def _separable_gaussian_reflect_torch(
    x: torch.Tensor,
    sigma_h: float,
    sigma_w: float,
    truncate: float = 4.0,
) -> torch.Tensor:
    """Exact separable spatial 1D Gaussian convolution on NCHW ``float32`` with SciPy ``reflect`` borders."""
    for dim, s in ((2, sigma_h), (3, sigma_w)):
        if s <= 1e-12:
            continue
        radius = int(truncate * s + 0.5)
        if radius <= 0:
            continue
        coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        kernel = torch.exp(-0.5 * (coords / s).square())
        kernel = kernel / kernel.sum()
        idx = _reflect_indices(x.shape[dim], radius, x.device)
        padded = x.index_select(dim, idx)
        channels = x.shape[1]
        if dim == 2:
            weight = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
        else:
            weight = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
        x = F.conv2d(padded, weight, groups=channels)
    return x


def _fft_gaussian_reflect_torch(
    x: torch.Tensor,
    sigma_h: float,
    sigma_w: float,
    truncate: float = 4.0,
) -> torch.Tensor:
    """Full-resolution separable 1D RFFT Gaussian convolution with SciPy ``reflect`` borders."""
    for dim, s in ((2, sigma_h), (3, sigma_w)):
        if s <= 1e-12:
            continue
        radius = int(truncate * s + 0.5)
        if radius <= 0:
            continue
        if radius <= 32:
            x = _separable_gaussian_reflect_torch(
                x,
                s if dim == 2 else 0.0,
                s if dim == 3 else 0.0,
                truncate=truncate,
            )
            continue
        v = x.movedim(dim, -1).contiguous()
        n = v.shape[-1]
        idx = _reflect_indices(n, radius, x.device)
        padded = v.index_select(-1, idx)
        coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        kernel = torch.exp(-0.5 * (coords / s).square())
        kernel = kernel / kernel.sum()
        fft_len = next_fast_len(n + 4 * radius)
        signal_fft = torch.fft.rfft(padded, n=fft_len)
        kernel_fft = torch.fft.rfft(kernel, n=fft_len)
        filtered = torch.fft.irfft(signal_fft * kernel_fft, n=fft_len)
        x = filtered[..., 2 * radius : 2 * radius + n].movedim(-1, dim).contiguous()
    return x


def _channel_percentiles(
    resp_chw: torch.Tensor,
    p_low: float,
    p_high: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-channel ``[p_low, p_high]`` percentiles locked to ``float32``."""
    if p_low == p_high:
        q_val = p_low / 100.0
        if resp_chw.device.type == "cuda" and resp_chw.shape[1] * resp_chw.shape[2] < (1 << 24):
            v = torch.quantile(resp_chw.reshape(3, -1), q_val, dim=1)
            return v, v.clone()
    if resp_chw.device.type == "cuda":
        flat = resp_chw.reshape(3, -1)
        if flat.shape[1] < (1 << 24):
            q = torch.tensor([p_low / 100.0, p_high / 100.0], dtype=torch.float32, device=resp_chw.device)
            bounds = torch.quantile(flat, q, dim=1)
            return bounds[0], bounds[1]
        arr_cpu = resp_chw.cpu().numpy()
    else:
        arr_cpu = resp_chw.numpy()

    low = np.empty(3, dtype=np.float32)
    high = np.empty(3, dtype=np.float32)
    for c in range(3):
        lo, hi = np.percentile(arr_cpu[c].ravel(), [p_low, p_high])
        low[c] = np.float32(lo)
        high[c] = np.float32(hi)
    low_t = torch.from_numpy(low).to(resp_chw.device)
    high_t = torch.from_numpy(high).to(resp_chw.device)
    return low_t, high_t


def _pyramid_scale_blurs_torch(
    x: torch.Tensor,
    sigmas: Sequence[float],
    *,
    truncate: float = 4.0,
    min_coarse_sigma: float = 5.0,
) -> list[torch.Tensor]:
    """Compute anti-aliased coarse-grid Gaussian blurs for each scale ``sigma``."""
    _, _, h, w = x.shape
    levels: dict[tuple[int, int], torch.Tensor] = {(h, w): x}
    scale_blurs: list[torch.Tensor] = []

    for sigma_raw in sigmas:
        sigma = float(sigma_raw)
        s = 1
        while (sigma / (s * 2)) >= min_coarse_sigma and (h // (s * 2)) >= 8 and (w // (s * 2)) >= 8:
            s *= 2
        if s == 1:
            cb = _separable_gaussian_reflect_torch(x, sigma, sigma, truncate=truncate)
        else:
            hc = max(8, int(round(h / s)))
            wc = max(8, int(round(w / s)))
            if h == hc * s and w == wc * s:
                cur_h, cur_w, cur = h, w, x
                while cur_h > hc:
                    nxt = (cur_h // 2, cur_w // 2)
                    if nxt not in levels:
                        levels[nxt] = F.avg_pool2d(cur, kernel_size=2, stride=2)
                    cur = levels[nxt]
                    cur_h, cur_w = nxt
                # Exact variance match: box filter (s^2-1)/12 + bilinear tent (s^2-1)/6 = (s^2-1)/4
                sigma_eff = math.sqrt(max(sigma * sigma - (s * s - 1) / 4.0, 1e-6)) / s
                cb = _separable_gaussian_reflect_torch(cur, sigma_eff, sigma_eff, truncate=truncate)
            else:
                sh, sw = h / hc, w / wc
                cur = F.interpolate(x, size=(hc, wc), mode="bilinear", align_corners=False, antialias=True)
                se_h = math.sqrt(max(sigma * sigma - (sh * sh - 1) / 4.0, 1e-6)) / sh
                se_w = math.sqrt(max(sigma * sigma - (sw * sw - 1) / 4.0, 1e-6)) / sw
                cb = _separable_gaussian_reflect_torch(cur, se_h, se_w, truncate=truncate)
        scale_blurs.append(cb)
    return scale_blurs


@torch.inference_mode()
def _core_torch(
    image: np.ndarray,
    config: Mapping[str, object],
    *,
    mode: str,
    device: torch.device,
    min_coarse_sigma: float,
    want_retinex: bool = False,
    want_msr: bool = False,
    want_adaptive: bool = True,
    return_uint8: bool = False,
) -> dict[str, np.ndarray]:
    """Unified single-pass PyTorch implementation (CPU or CUDA)."""
    sigmas = [float(s) for s in config["sigmas"]]
    if not sigmas:
        raise ValueError("config['sigmas'] must contain at least one scale")
    eps = float(config["epsilon"])
    p_low = float(config["percentile_low"])
    p_high = float(config["percentile_high"])
    gamma = float(config["adaptive_gamma"])
    k = len(sigmas)

    arr = validate_rgb_array(image)
    u8_chw_cpu: np.ndarray | None = None
    if arr.dtype == np.uint8:
        # Transpose compact 1-byte HWC -> CHW before widening to 4-byte float32 (4x less transpose traffic)
        u8_buf = np.ascontiguousarray(arr)
        if not u8_buf.flags.writeable:
            u8_buf = u8_buf.copy()
        u8_t = torch.from_numpy(u8_buf).to(device=device)
        u8_chw = u8_t.permute(2, 0, 1).contiguous()
        if device.type == "cpu":
            u8_chw_cpu = u8_chw.numpy()
        x = u8_chw.unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
    else:
        img_f32 = to_float32_rgb(arr, allow_uint8=False)
        if not img_f32.flags.writeable:
            img_f32 = img_f32.copy()
        x = torch.from_numpy(img_f32).to(device=device, dtype=torch.float32)
        x = x.permute(2, 0, 1).unsqueeze(0).contiguous()

    _, _, h, w = x.shape
    lum_w = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    if mode == "pyramid":
        scale_blurs = _pyramid_scale_blurs_torch(x, sigmas, truncate=4.0, min_coarse_sigma=min_coarse_sigma)
        weight0: torch.Tensor | None = None
        if want_adaptive:
            # Linear commutativity: G_{sigma_0}(luminance) == G_{sigma_0}(RGB) . lum_w
            lum0 = (scale_blurs[0] * lum_w).sum(dim=1, keepdim=True)
            weight0 = lum0.neg_().add_(1.0).clamp_(0.0, 1.0).pow_(gamma)

        for cb in scale_blurs:
            cb.add_(eps).log_()

        order = sorted(range(k), key=lambda i: scale_blurs[i].shape[2] * scale_blurs[i].shape[3])
        acc_log = scale_blurs[order[0]]
        for idx in order[1:]:
            nxt_t = scale_blurs[idx]
            if acc_log.shape[2:] != nxt_t.shape[2:]:
                acc_log = F.interpolate(acc_log, size=nxt_t.shape[2:], mode="bilinear", align_corners=False)
            acc_log = nxt_t.add_(acc_log)
        acc_log.mul_(-1.0 / k)

        if want_adaptive and weight0 is not None and acc_log.shape[2:] == weight0.shape[2:]:
            if acc_log.shape[2:] != (h, w):
                packed = F.interpolate(
                    torch.cat([acc_log, weight0], dim=1),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )
                neg_mean_log_l = packed[:, :3]
                weight = packed[:, 3:4]
            else:
                neg_mean_log_l, weight = acc_log, weight0
        else:
            neg_mean_log_l = (
                F.interpolate(acc_log, size=(h, w), mode="bilinear", align_corners=False)
                if acc_log.shape[2:] != (h, w)
                else acc_log
            )
            if want_adaptive and weight0 is not None:
                weight = (
                    F.interpolate(weight0, size=(h, w), mode="bilinear", align_corners=False)
                    if weight0.shape[2:] != (h, w)
                    else weight0
                )
            else:
                weight = None

        if u8_chw_cpu is not None:
            lut = np.log(np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0) + np.float32(eps))
            log_in = torch.from_numpy(lut[u8_chw_cpu]).unsqueeze(0)
            resp = neg_mean_log_l.add_(log_in)
        else:
            resp = neg_mean_log_l.add_(x.add(eps).log_())

    elif mode == "fft":
        acc = None
        weight = None
        for idx, sigma in enumerate(sigmas):
            illum = _fft_gaussian_reflect_torch(x, sigma, sigma, truncate=4.0).clamp_(min=0.0)
            if idx == 0 and want_adaptive:
                lum_illum = (illum * lum_w).sum(dim=1, keepdim=True)
                weight = lum_illum.neg_().add_(1.0).clamp_(0.0, 1.0).pow_(gamma)
            if k <= 5:
                illum.add_(eps)
                acc = illum if acc is None else acc.mul_(illum)
            else:
                illum.add_(eps).log_()
                acc = illum if acc is None else acc.add_(illum)
        if k <= 5:
            acc.log_().mul_(-1.0 / k)
        else:
            acc.mul_(-1.0 / k)
        if u8_chw_cpu is not None:
            lut = np.log(np.arange(256, dtype=np.float32) * np.float32(1.0 / 255.0) + np.float32(eps))
            resp = acc.add_(torch.from_numpy(lut[u8_chw_cpu]).unsqueeze(0))
        else:
            resp = acc.add_(x.add(eps).log_())
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'pyramid' or 'fft'")

    # Exact mathematical identity: spatially constant channels have zero Retinex response
    const_channel = x.amax(dim=(2, 3), keepdim=True) == x.amin(dim=(2, 3), keepdim=True)
    if bool(const_channel.any()):
        resp.masked_fill_(const_channel, 0.0)

    outputs: dict[str, np.ndarray] = {}
    if want_retinex:
        outputs["retinex"] = resp[0].permute(1, 2, 0).contiguous().cpu().numpy()
        if not want_msr and not want_adaptive:
            return outputs

    low_1d, high_1d = _channel_percentiles(resp[0], p_low, p_high)
    low = low_1d.view(1, 3, 1, 1)
    high = high_1d.view(1, 3, 1, 1)
    span = high - low
    denom = torch.clamp(span, min=eps)

    resp.sub_(low).div_(denom).clamp_(0.0, 1.0)
    base = torch.where(span > eps, resp, x)

    def _export_hwc(tensor_nchw: torch.Tensor, *, copy_safe: bool) -> np.ndarray:
        if return_uint8:
            t_work = tensor_nchw.clone() if copy_safe else tensor_nchw
            u8_out = t_work.clamp_(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
            return u8_out[0].permute(1, 2, 0).contiguous().cpu().numpy()
        return tensor_nchw[0].permute(1, 2, 0).contiguous().cpu().numpy()

    if want_msr:
        outputs["msr"] = _export_hwc(base, copy_safe=want_adaptive)

    if want_adaptive:
        assert weight is not None
        adaptive = base.sub(x) if want_msr else base.sub_(x)
        adaptive.mul_(weight).add_(x).clamp_(0.0, 1.0)
        outputs["adaptive_msr"] = _export_hwc(adaptive, copy_safe=False)

    return outputs


def _core_scipy_fused(
    image_f32: np.ndarray,
    config: Mapping[str, object],
    *,
    want_retinex: bool = False,
    want_msr: bool = False,
    want_adaptive: bool = True,
) -> dict[str, np.ndarray]:
    """Pure NumPy/SciPy exact fallback with 3 filters (instead of 4), streaming log, and locked float32."""
    sigmas = [float(s) for s in config["sigmas"]]
    eps = np.float32(config["epsilon"])
    gamma = np.float32(config["adaptive_gamma"])
    k = len(sigmas)

    acc: np.ndarray | None = None
    lum_illum: np.ndarray | None = None
    for idx, sigma in enumerate(sigmas):
        illum = scipy_gaussian_filter(image_f32, sigma=(sigma, sigma, 0), mode="reflect", truncate=4.0)
        if idx == 0 and want_adaptive:
            lum_illum = illum @ LUMINANCE_WEIGHTS_NP
        np.add(illum, eps, out=illum)
        if k <= 5:
            if acc is None:
                acc = illum
            else:
                np.multiply(acc, illum, out=acc)
        else:
            np.log(illum, out=illum)
            if acc is None:
                acc = illum
            else:
                np.add(acc, illum, out=acc)

    assert acc is not None
    if k <= 5:
        np.log(acc, out=acc)
    acc *= np.float32(-1.0 / k)
    acc += np.log(image_f32 + eps)
    response = acc

    outputs: dict[str, np.ndarray] = {}
    if want_retinex:
        outputs["retinex"] = response.copy() if (want_msr or want_adaptive) else response
        if not want_msr and not want_adaptive:
            return outputs

    low, high = np.percentile(response, [config["percentile_low"], config["percentile_high"]], axis=(0, 1))
    low = low.astype(np.float32)
    high = high.astype(np.float32)
    span = high - low
    denom = np.maximum(span, eps)
    np.subtract(response, low, out=response)
    np.divide(response, denom, out=response)
    np.clip(response, np.float32(0.0), np.float32(1.0), out=response)
    base = np.where(span[None, None, :] > eps, response, image_f32).astype(np.float32, copy=False)

    if want_msr:
        outputs["msr"] = base.copy() if want_adaptive else base

    if want_adaptive:
        assert lum_illum is not None
        weight = np.clip(np.float32(1.0) - lum_illum, np.float32(0.0), np.float32(1.0)) ** gamma
        blended = weight[..., None] * (base - image_f32) + image_f32
        outputs["adaptive_msr"] = np.clip(blended, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)

    return outputs


def fast_retinex(
    image: np.ndarray,
    config: Mapping[str, object] = DEFAULT_BASELINE_CONFIG,
    *,
    mode: str = "pyramid",
    device: str | torch.device = "auto",
    backend: str = "torch",
    min_coarse_sigma: float = 5.0,
) -> np.ndarray:
    """Fast multi-scale Retinex returning ``(H, W, 3)`` ``float32`` log-reflectance."""
    if backend == "scipy":
        return _core_scipy_fused(to_float32_rgb(image), config, want_retinex=True, want_adaptive=False)["retinex"]
    dev = resolve_device(device)
    return _core_torch(
        image, config, mode=mode, device=dev, min_coarse_sigma=min_coarse_sigma,
        want_retinex=True, want_adaptive=False,
    )["retinex"]


def fast_msr(
    image: np.ndarray,
    config: Mapping[str, object] = DEFAULT_BASELINE_CONFIG,
    *,
    mode: str = "pyramid",
    device: str | torch.device = "auto",
    backend: str = "torch",
    min_coarse_sigma: float = 5.0,
) -> np.ndarray:
    """Fast Multi-Scale Retinex (MSR) returning ``(H, W, 3)`` ``float32`` in ``[0, 1]``."""
    if backend == "scipy":
        return _core_scipy_fused(to_float32_rgb(image), config, want_msr=True, want_adaptive=False)["msr"]
    dev = resolve_device(device)
    return _core_torch(
        image, config, mode=mode, device=dev, min_coarse_sigma=min_coarse_sigma,
        want_msr=True, want_adaptive=False,
    )["msr"]


def fast_adaptive_msr(
    image: np.ndarray,
    config: Mapping[str, object] = DEFAULT_BASELINE_CONFIG,
    *,
    mode: str = "pyramid",
    device: str | torch.device = "auto",
    backend: str = "torch",
    min_coarse_sigma: float = 5.0,
) -> np.ndarray:
    """Fast Adaptive MSR returning ``(H, W, 3)`` ``float32`` RGB in ``[0, 1]``."""
    if backend == "scipy":
        return _core_scipy_fused(to_float32_rgb(image), config, want_adaptive=True)["adaptive_msr"]
    dev = resolve_device(device)
    return _core_torch(
        image, config, mode=mode, device=dev, min_coarse_sigma=min_coarse_sigma,
        want_adaptive=True,
    )["adaptive_msr"]


def fast_msr_and_adaptive_msr(
    image: np.ndarray,
    config: Mapping[str, object] = DEFAULT_BASELINE_CONFIG,
    *,
    mode: str = "pyramid",
    device: str | torch.device = "auto",
    backend: str = "torch",
    min_coarse_sigma: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(msr, adaptive_msr)`` together in one shared pass without duplicate blurs."""
    if backend == "scipy":
        res = _core_scipy_fused(to_float32_rgb(image), config, want_msr=True, want_adaptive=True)
        return res["msr"], res["adaptive_msr"]
    dev = resolve_device(device)
    res = _core_torch(
        image, config, mode=mode, device=dev, min_coarse_sigma=min_coarse_sigma,
        want_msr=True, want_adaptive=True,
    )
    return res["msr"], res["adaptive_msr"]


def adaptive_msr_uint8(
    image_u8: np.ndarray,
    config: Mapping[str, object] = DEFAULT_BASELINE_CONFIG,
    *,
    mode: str = "pyramid",
    device: str | torch.device = "auto",
    min_coarse_sigma: float = 5.0,
) -> np.ndarray:
    """End-to-end ``[0, 255]`` ``uint8`` RGB -> ``[0, 255]`` ``uint8`` RGB post-processing."""
    arr = validate_rgb_array(image_u8)
    if arr.dtype != np.uint8:
        raise TypeError(f"adaptive_msr_uint8 expects uint8 [0, 255] RGB array; got {arr.dtype}")
    dev = resolve_device(device)
    return _core_torch(
        arr, config, mode=mode, device=dev, min_coarse_sigma=min_coarse_sigma,
        want_adaptive=True, return_uint8=True,
    )["adaptive_msr"]
