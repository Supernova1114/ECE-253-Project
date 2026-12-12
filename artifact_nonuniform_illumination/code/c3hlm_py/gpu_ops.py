"""PyTorch CUDA-accelerated tensor primitives for C3HLM `gpu_fast` mode."""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from .airlight import _matlab_colon_range, _wu_split_from_hists
except ImportError:
    from airlight import _matlab_colon_range, _wu_split_from_hists

_RGB2GRAY_WEIGHTS_TUPLE = (0.298936021293775, 0.587043074451121, 0.114020904255104)

_M_SRGB_TO_XYZ_D50_LIST = [
    [0.4360747, 0.3850649, 0.1430804],
    [0.2225045, 0.7168786, 0.0606169],
    [0.0139322, 0.0971045, 0.7141733],
]
_M_XYZ_D50_TO_SRGB_LIST = np.linalg.inv(np.array(_M_SRGB_TO_XYZ_D50_LIST, dtype=np.float64)).tolist()
_D50_WHITE_TUPLE = (0.96422, 1.0, 0.82521)
_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


def _require_torch():
    if torch is None:  # pragma: no cover
        raise ImportError(
            "PyTorch is required for C3HLM `gpu_fast` mode. "
            "On Google Colab PyTorch CUDA is pre-installed; otherwise install PyTorch with CUDA support."
        ) from _TORCH_IMPORT_ERROR
    return torch


def rgb2gray_matlab_torch(rgb: "torch.Tensor") -> "torch.Tensor":
    """Convert (H, W, 3) or 2D tensor to MATLAB-equivalent grayscale tensor."""
    t = _require_torch()
    if rgb.ndim == 2:
        return rgb
    if rgb.ndim == 3 and rgb.shape[2] == 3:
        w = rgb.new_tensor(_RGB2GRAY_WEIGHTS_TUPLE)
        return rgb[..., 0] * w[0] + rgb[..., 1] * w[1] + rgb[..., 2] * w[2]
    raise ValueError(f"Expected 2D or (H, W, 3) tensor, got shape {tuple(rgb.shape)}")


def srgb2lab_icc_torch(rgb: "torch.Tensor") -> "torch.Tensor":
    """Convert sRGB tensor in [0, 1] (..., 3) to ICC D50 CIE Lab matching MATLAB makecform('srgb2lab')."""
    t = _require_torch()
    if rgb.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {tuple(rgb.shape)}")

    srgb = torch.clamp(rgb, 0.0, 1.0)
    linear = torch.where(
        srgb <= 0.04045,
        srgb / 12.92,
        torch.pow(torch.clamp((srgb + 0.055) / 1.055, min=0.0), 2.4),
    )

    m_t = srgb.new_tensor(_M_SRGB_TO_XYZ_D50_LIST).t()
    d50 = srgb.new_tensor(_D50_WHITE_TUPLE)
    xyz_norm = torch.matmul(linear, m_t) / d50

    f = torch.where(
        xyz_norm > _LAB_EPS,
        torch.pow(torch.clamp(xyz_norm, min=_LAB_EPS), 1.0 / 3.0),
        (_LAB_KAPPA * xyz_norm + 16.0) / 116.0,
    )
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return torch.stack((L, a, b), dim=-1)


def lab2srgb_icc_torch(lab: "torch.Tensor") -> "torch.Tensor":
    """Convert ICC D50 CIE Lab tensor (..., 3) back to sRGB in [0, 1]."""
    t = _require_torch()
    if lab.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3, got shape {tuple(lab.shape)}")

    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    fx3 = fx * fx * fx
    fz3 = fz * fz * fz

    xr = torch.where(fx3 > _LAB_EPS, fx3, (116.0 * fx - 16.0) / _LAB_KAPPA)
    yr = torch.where(L > _LAB_KAPPA * _LAB_EPS, fy * fy * fy, L / _LAB_KAPPA)
    zr = torch.where(fz3 > _LAB_EPS, fz3, (116.0 * fz - 16.0) / _LAB_KAPPA)

    d50 = lab.new_tensor(_D50_WHITE_TUPLE)
    m_inv_t = lab.new_tensor(_M_XYZ_D50_TO_SRGB_LIST).t()
    xyz = torch.stack((xr, yr, zr), dim=-1) * d50
    linear = torch.clamp(torch.matmul(xyz, m_inv_t), 0.0, 1.0)

    srgb = torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * torch.pow(torch.clamp(linear, min=0.0031308), 1.0 / 2.4) - 0.055,
    )
    return torch.clamp(srgb, 0.0, 1.0)


def imadjust_matlab_torch(img: "torch.Tensor", tol: tuple[float, float] = (0.01, 0.99)) -> "torch.Tensor":
    """GPU port of MATLAB 1-argument imadjust(img) using 256-bin stretchlim."""
    t = _require_torch()
    if img.numel() == 0:
        return img.clone()

    bins = torch.round(torch.clamp(img, 0.0, 1.0) * 255.0).to(torch.int64).reshape(-1)
    hist = torch.bincount(bins, minlength=256).to(torch.float64)
    total = float(hist.sum().item())
    if total <= 0.0:
        return torch.clamp(img, 0.0, 1.0)

    cdf = torch.cumsum(hist, dim=0) / total
    low_idx = int(torch.argmax((cdf > tol[0]).to(torch.int32)).item())
    high_idx = int(torch.argmax((cdf >= tol[1]).to(torch.int32)).item())

    if low_idx >= high_idx:
        low_val = 0.0
        high_val = 1.0
    else:
        low_val = low_idx / 255.0
        high_val = high_idx / 255.0

    return torch.clamp((img - low_val) / (high_val - low_val), 0.0, 1.0)


def quantize_wu_gpu_hist(im_c_gpu: "torch.Tensor", n_colors: int = 1000) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Compute 5-bit 32^3 histograms on GPU, run deterministic Wu box splitting, return GPU clusters."""
    t = _require_torch()
    if im_c_gpu.ndim != 3 or im_c_gpu.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) tensor, got {tuple(im_c_gpu.shape)}")
    total_pixels = int(im_c_gpu.shape[0] * im_c_gpu.shape[1])
    if total_pixels == 0:
        raise ValueError("Empty image")

    u8 = torch.round(torch.clamp(im_c_gpu, 0.0, 1.0) * 255.0).to(torch.int32)
    q_flat = (
        ((u8[:, :, 0].reshape(-1) >> 3) << 10)
        | ((u8[:, :, 1].reshape(-1) >> 3) << 5)
        | (u8[:, :, 2].reshape(-1) >> 3)
    ).to(torch.int64)

    r_flat = im_c_gpu[:, :, 0].reshape(-1).to(torch.float64)
    g_flat = im_c_gpu[:, :, 1].reshape(-1).to(torch.float64)
    b_flat = im_c_gpu[:, :, 2].reshape(-1).to(torch.float64)
    m2_flat = r_flat * r_flat + g_flat * g_flat + b_flat * b_flat

    # Transfer only 5 compact 32,768-bin tables (~1.3 MB) to CPU for Wu tree splitting
    wt_hist = torch.bincount(q_flat, minlength=32768).to(torch.float64).cpu().numpy()
    mr_hist = torch.bincount(q_flat, weights=r_flat, minlength=32768).cpu().numpy()
    mg_hist = torch.bincount(q_flat, weights=g_flat, minlength=32768).cpu().numpy()
    mb_hist = torch.bincount(q_flat, weights=b_flat, minlength=32768).cpu().numpy()
    m2_hist = torch.bincount(q_flat, weights=m2_flat, minlength=32768).cpu().numpy()

    pts_np, w_np = _wu_split_from_hists(
        wt_hist, mr_hist, mg_hist, mb_hist, m2_hist, total_pixels=total_pixels, n_colors=n_colors
    )
    dev = im_c_gpu.device
    return (
        t.from_numpy(pts_np).to(device=dev, dtype=torch.float64),
        t.from_numpy(w_np).to(device=dev, dtype=torch.float64),
    )


def vote_2d_gpu(
    points_2d: "torch.Tensor",
    points_weight: "torch.Tensor",
    directions: "torch.Tensor",
    a_all: "torch.Tensor",
    thres: float,
    chunk_size: int = 128,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Chunked vectorized GPU Hough voting matching estimate_airlight.m vote_2D."""
    t = _require_torch()
    n_a = int(a_all.shape[0])
    n_pts = int(points_2d.shape[0])
    n_dirs = int(directions.shape[0])

    scores = torch.zeros(n_a, device=a_all.device, dtype=torch.float64)
    if n_pts == 0 or n_a == 0 or n_dirs == 0:
        return (a_all[0] if n_a > 0 else torch.zeros(2, device=a_all.device, dtype=torch.float64)), scores

    dir_mat = torch.stack((directions[:, 1], -directions[:, 0]), dim=0)  # (2, n_dirs)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    two_thres = 2.0 * float(thres)

    for start in range(0, n_a, chunk_size):
        end = min(start + chunk_size, n_a)
        bsz = end - start
        a_blk = a_all[start:end]

        dx = a_blk[:, 0:1] - points_2d[None, :, 0]
        dy = a_blk[:, 1:2] - points_2d[None, :, 1]
        valid = (dx > 0.0) & (dy > 0.0)

        r = torch.hypot(dx, dy)
        limit = two_thres * (r * inv_sqrt2 + 1.0)

        dxy = torch.stack((dx, dy), dim=-1).reshape(bsz * n_pts, 2)
        dist = torch.abs(torch.matmul(dxy, dir_mat).reshape(bsz, n_pts, n_dirs))

        votes = valid.unsqueeze(2) & (dist < limit.unsqueeze(2))
        dir_ok = votes.sum(dim=1) >= 2
        pt_ok = (votes & dir_ok.unsqueeze(1)).any(dim=2)

        pw_dist = points_weight.unsqueeze(0) * (5.0 * torch.exp(-r) + 1.0)
        scores[start:end] = torch.where(pt_ok, pw_dist, torch.zeros_like(pw_dist)).sum(dim=1)

    best_idx = int(torch.argmax(scores).item())
    return a_all[best_idx], scores


def estimate_airlight_gpu(
    im_c_gpu: "torch.Tensor",
    amin: float | Sequence[float] = (0.0, 0.05, 0.1),
    amax: float | Sequence[float] = (1.0, 1.0, 1.0),
    n_colors: int = 1000,
    spacing: float = 0.02,
    k_angles: int = 40,
    thres: float = 0.01,
    chunk_size: int = 128,
) -> tuple["torch.Tensor", dict]:
    """Estimate 3D global airlight on GPU via 5-bit histogram quantization + 3x2D Hough voting."""
    t = _require_torch()
    dev = im_c_gpu.device

    if np.isscalar(amin):
        amin_vec = (float(amin), float(amin), float(amin))
    else:
        amin_vec = (float(amin[0]), float(amin[1]), float(amin[2]))

    if np.isscalar(amax):
        amax_vec = (float(amax), float(amax), float(amax))
    else:
        amax_vec = (float(amax[0]), float(amax[1]), float(amax[2]))

    t0 = time.perf_counter()
    points, points_weight = quantize_wu_gpu_hist(im_c_gpu, n_colors=n_colors)
    t_quant = time.perf_counter() - t0

    t1 = time.perf_counter()
    angle_np = np.linspace(0.0, math.pi, k_angles, dtype=np.float64)[:-1]
    angles = t.from_numpy(angle_np).to(device=dev, dtype=torch.float64)
    directions = torch.stack((torch.sin(angles), torch.cos(angles)), dim=1)

    ar_np = _matlab_colon_range(amin_vec[0], spacing, amax_vec[0])
    ag_np = _matlab_colon_range(amin_vec[1], spacing, amax_vec[1])
    ab_np = _matlab_colon_range(amin_vec[2], spacing, amax_vec[2])

    ar = t.from_numpy(ar_np).to(device=dev, dtype=torch.float64)
    ag = t.from_numpy(ag_np).to(device=dev, dtype=torch.float64)
    ab = t.from_numpy(ab_np).to(device=dev, dtype=torch.float64)

    def _gen_2d(v1: "torch.Tensor", v2: "torch.Tensor") -> "torch.Tensor":
        return torch.stack((v1.repeat_interleave(v2.numel()), v2.repeat(v1.numel())), dim=1)

    _, avote_rg = vote_2d_gpu(points[:, 0:2], points_weight, directions, _gen_2d(ar, ag), thres, chunk_size)
    _, avote_gb = vote_2d_gpu(points[:, 1:3], points_weight, directions, _gen_2d(ag, ab), thres, chunk_size)
    _, avote_rb = vote_2d_gpu(points[:, [0, 2]], points_weight, directions, _gen_2d(ar, ab), thres, chunk_size)

    max_val = float(torch.max(torch.stack((avote_rg.max(), avote_gb.max(), avote_rb.max()))).item())
    if max_val <= 0.0:
        max_val = 1.0

    nr, ng, nb = int(ar.numel()), int(ag.numel()), int(ab.numel())
    rg_grid = (avote_rg / max_val).reshape(nr, ng)
    gb_grid = (avote_gb / max_val).reshape(ng, nb)
    rb_grid = (avote_rb / max_val).reshape(nr, nb)

    avote_all = rg_grid[:, :, None] * rb_grid[:, None, :] * gb_grid[None, :, :]
    # Exact MATLAB column-major tie-breaking
    best_f = int(torch.argmax(avote_all.permute(2, 1, 0).reshape(-1)).item())
    idx_b = best_f // (nr * ng)
    rem = best_f % (nr * ng)
    idx_g = rem // nr
    idx_r = rem % nr

    a_out = torch.stack((ar[idx_r], ag[idx_g], ab[idx_b]))
    t_vote = time.perf_counter() - t1

    info = {
        "quantize_time_s": t_quant,
        "vote_time_s": t_vote,
        "num_clusters": int(points.shape[0]),
        "grid_shape": (nr, ng, nb),
    }
    return a_out, info


def slic_gpu(
    rgb_gpu: "torch.Tensor",
    n_segments: int = 20000,
    compactness: float = 10.0,
    max_num_iter: int = 6,
) -> tuple["torch.Tensor", int]:
    """Vectorized pure-PyTorch 2D grid SLIC superpixel segmentation on GPU."""
    t = _require_torch()
    dev = rgb_gpu.device
    h, w, _ = rgb_gpu.shape
    n_seg = min(max(1, int(n_segments)), h * w)

    lab = srgb2lab_icc_torch(rgb_gpu).to(torch.float32)

    gh = max(1, int(round(math.sqrt(n_seg * h / float(w)))))
    gw = max(1, int(round(n_seg / float(gh))))
    m_clusters = gh * gw
    sy = h / float(gh)
    sx = w / float(gw)
    step = math.sqrt(sy * sx)
    spatial_w = (float(compactness) ** 2) / max(step * step, 1.0)

    # Initial grid centers nudged to lowest 3x3 gradient magnitude neighbor
    cy = torch.clamp(((torch.arange(gh, device=dev, dtype=torch.float32) + 0.5) * sy).long(), 0, h - 1)
    cx = torch.clamp(((torch.arange(gw, device=dev, dtype=torch.float32) + 0.5) * sx).long(), 0, w - 1)

    if h >= 3 and w >= 3:
        grad_y = torch.zeros((h, w), device=dev, dtype=torch.float32)
        grad_x = torch.zeros((h, w), device=dev, dtype=torch.float32)
        grad_y[1:-1, :] = torch.sum((lab[2:, :, :] - lab[:-2, :, :]) ** 2, dim=2)
        grad_x[:, 1:-1] = torch.sum((lab[:, 2:, :] - lab[:, :-2, :]) ** 2, dim=2)
        grad = grad_y + grad_x

        cy_grid = cy[:, None].expand(gh, gw)
        cx_grid = cx[None, :].expand(gh, gw)
        best_g = grad[cy_grid, cx_grid]
        seed_y = cy_grid.clone()
        seed_x = cx_grid.clone()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny = torch.clamp(cy_grid + dy, 0, h - 1)
                nx = torch.clamp(cx_grid + dx, 0, w - 1)
                ng = grad[ny, nx]
                better = ng < best_g
                best_g = torch.where(better, ng, best_g)
                seed_y = torch.where(better, ny, seed_y)
                seed_x = torch.where(better, nx, seed_x)
    else:
        seed_y = cy[:, None].expand(gh, gw)
        seed_x = cx[None, :].expand(gh, gw)

    centers = torch.cat(
        (lab[seed_y, seed_x], seed_y.unsqueeze(-1).to(torch.float32), seed_x.unsqueeze(-1).to(torch.float32)),
        dim=-1,
    )  # (gh, gw, 5)

    yy_1d = torch.arange(h, device=dev, dtype=torch.float32)
    xx_1d = torch.arange(w, device=dev, dtype=torch.float32)
    yy = yy_1d[:, None]  # (H, 1)
    xx = xx_1d[None, :]  # (1, W)

    cell_y = torch.clamp((yy / sy).long(), 0, gh - 1)
    cell_x = torch.clamp((xx / sx).long(), 0, gw - 1)

    l_img = lab[:, :, 0]
    a_img = lab[:, :, 1]
    b_img = lab[:, :, 2]

    l_flat = l_img.reshape(-1)
    a_flat = a_img.reshape(-1)
    b_flat = b_img.reshape(-1)
    y_flat = yy.expand(h, w).reshape(-1)
    x_flat = xx.expand(h, w).reshape(-1)

    best_lbl = torch.zeros((h, w), device=dev, dtype=torch.int64)
    for _ in range(max_num_iter):
        best_dist = torch.full((h, w), float("inf"), device=dev, dtype=torch.float32)
        for dy in (-1, 0, 1):
            ny = torch.clamp(cell_y + dy, 0, gh - 1)
            for dx in (-1, 0, 1):
                nx = torch.clamp(cell_x + dx, 0, gw - 1)
                c = centers[ny, nx]  # (H, W, 5)
                dl = l_img - c[:, :, 0]
                da = a_img - c[:, :, 1]
                db = b_img - c[:, :, 2]
                dyy = yy - c[:, :, 3]
                dxx = xx - c[:, :, 4]
                dist = (dl * dl + da * da + db * db) + spatial_w * (dyy * dyy + dxx * dxx)
                cand_lbl = ny * gw + nx
                better = dist < best_dist
                best_dist = torch.where(better, dist, best_dist)
                best_lbl = torch.where(better, cand_lbl, best_lbl)

        lbl_flat = best_lbl.reshape(-1)
        counts = torch.bincount(lbl_flat, minlength=m_clusters)
        sum_l = torch.bincount(lbl_flat, weights=l_flat, minlength=m_clusters)
        sum_a = torch.bincount(lbl_flat, weights=a_flat, minlength=m_clusters)
        sum_b = torch.bincount(lbl_flat, weights=b_flat, minlength=m_clusters)
        sum_y = torch.bincount(lbl_flat, weights=y_flat, minlength=m_clusters)
        sum_x = torch.bincount(lbl_flat, weights=x_flat, minlength=m_clusters)

        non_empty = counts > 0
        inv_cnt = torch.where(non_empty, 1.0 / counts.clamp(min=1).to(torch.float32), torch.zeros_like(sum_l))
        new_centers = torch.stack((sum_l * inv_cnt, sum_a * inv_cnt, sum_b * inv_cnt, sum_y * inv_cnt, sum_x * inv_cnt), dim=1)
        old_flat = centers.reshape(m_clusters, 5)
        centers = torch.where(non_empty.unsqueeze(1), new_centers, old_flat).reshape(gh, gw, 5)

    return best_lbl.to(torch.int32), m_clusters


def kmeans_2d_gpu(
    ab: "torch.Tensor",
    k: int = 1000,
    max_iter: int = 30,
    seed: int | None = 0,
    tile_size: int = 4096,
) -> tuple["torch.Tensor", int, int]:
    """GPU-accelerated 2D K-Means++ initialization + tiled exact Euclidean Lloyd iterations."""
    t = _require_torch()
    pts = ab.to(torch.float32).contiguous()
    dev = pts.device
    n_pts = int(pts.shape[0])
    if n_pts == 0:
        raise ValueError("Cannot cluster 0 superpixel points")

    k_eff = min(max(1, int(k)), n_pts)
    if k_eff == 1:
        return torch.zeros(n_pts, device=dev, dtype=torch.int32), 1, 0

    gen = torch.Generator(device=dev)
    if seed is not None:
        gen.manual_seed(int(seed))

    x0 = pts[:, 0]
    y0 = pts[:, 1]
    centers = torch.empty((k_eff, 2), device=dev, dtype=torch.float32)

    first_idx = int(torch.randint(0, n_pts, (1,), device=dev, generator=gen).item())
    centers[0] = pts[first_idx]
    dx = x0 - centers[0, 0]
    dy = y0 - centers[0, 1]
    min_d2 = dx * dx + dy * dy

    # Low-sync K-Means++ sampling on GPU
    rand_u = torch.rand((k_eff,), device=dev, generator=gen, dtype=torch.float32)
    for i in range(1, k_eff):
        cdf = torch.cumsum(min_d2, dim=0)
        total = cdf[-1]
        idx = torch.searchsorted(cdf, (rand_u[i] * total).unsqueeze(0), right=True)[0].clamp_(0, n_pts - 1)
        c_new = pts[idx]
        centers[i] = c_new
        if i + 1 < k_eff:
            dx = x0 - c_new[0]
            dy = y0 - c_new[1]
            min_d2 = torch.minimum(min_d2, dx * dx + dy * dy)

    pts_norm2 = (pts * pts).sum(dim=1, keepdim=True)  # (N, 1)
    labels = torch.zeros(n_pts, device=dev, dtype=torch.int64)
    prev_labels = torch.full((n_pts,), -1, device=dev, dtype=torch.int64)
    dists = torch.empty(n_pts, device=dev, dtype=torch.float32)

    iters_done = 0
    tol_changed = max(1, int(0.0005 * n_pts))
    for it in range(1, max_iter + 1):
        iters_done = it
        c_t = centers.t()
        c_norm2 = (centers * centers).sum(dim=1).unsqueeze(0)

        for start in range(0, n_pts, tile_size):
            end = min(start + tile_size, n_pts)
            d2 = pts_norm2[start:end] + c_norm2 - 2.0 * torch.matmul(pts[start:end], c_t)
            min_v, min_i = torch.min(d2, dim=1)
            dists[start:end] = torch.clamp(min_v, min=0.0)
            labels[start:end] = min_i

        changed = int((labels != prev_labels).sum().item())
        if changed == 0 or (it >= 5 and changed <= tol_changed):
            break
        prev_labels.copy_(labels)

        counts = torch.bincount(labels, minlength=k_eff)
        sum_x = torch.bincount(labels, weights=x0, minlength=k_eff)
        sum_y = torch.bincount(labels, weights=y0, minlength=k_eff)

        non_empty = counts > 0
        safe_cnt = counts.clamp(min=1).to(torch.float32)
        centers[non_empty, 0] = sum_x[non_empty] / safe_cnt[non_empty]
        centers[non_empty, 1] = sum_y[non_empty] / safe_cnt[non_empty]

        if not bool(torch.all(non_empty).item()):
            empty_ids = torch.nonzero(~non_empty, as_tuple=False).reshape(-1)
            n_empty = int(empty_ids.numel())
            _, far_idx = torch.topk(dists, k=min(n_empty, n_pts))
            centers[empty_ids] = pts[far_idx[:n_empty]]

    return labels.to(torch.int32), k_eff, iters_done


def pcr_tridiag_solve_torch(
    a: "torch.Tensor",
    b: "torch.Tensor",
    c: "torch.Tensor",
    d: "torch.Tensor",
) -> "torch.Tensor":
    """Solve M independent N-unknown tridiagonal systems in parallel via Parallel Cyclic Reduction (PCR).

    All inputs have shape (M, N) in float64 with a[:, 0] == 0 and c[:, -1] == 0.
    Executes in O(log2 N) vectorized tensor steps with zero Python row/column loops.
    """
    t = _require_torch()
    _m, n = d.shape
    if n == 1:
        return d / b

    a = a.clone()
    b = b.clone()
    c = c.clone()
    d = d.clone()

    stride = 1
    while stride < n:
        a_new = torch.zeros_like(a)
        b_new = b.clone()
        c_new = torch.zeros_like(c)
        d_new = d.clone()

        # Left elimination: row i >= stride eliminates a[i] using row i - stride
        k1 = a[:, stride:] / b[:, :-stride]
        b_new[:, stride:] -= k1 * c[:, :-stride]
        d_new[:, stride:] -= k1 * d[:, :-stride]
        a_new[:, stride:] = -k1 * a[:, :-stride]

        # Right elimination: row i < n - stride eliminates c[i] using row i + stride
        k2 = c[:, :-stride] / b[:, stride:]
        b_new[:, :-stride] -= k2 * a[:, stride:]
        d_new[:, :-stride] -= k2 * d[:, stride:]
        c_new[:, :-stride] = -k2 * c[:, stride:]

        a, b, c, d = a_new, b_new, c_new, d_new
        stride <<= 1

    return d / b


def wls_relative_residual_matrix_free_torch(
    u: "torch.Tensor",
    in_work: "torch.Tensor",
    dw: "torch.Tensor",
    dx: "torch.Tensor",
    dy: "torch.Tensor",
) -> float:
    """Compute exact ||A u - b||_2 / ||b||_2 on GPU without constructing a sparse matrix."""
    t = _require_torch()
    h, w = u.shape
    au = dw * u
    if h > 1:
        vd = -dy[:-1, :] * (u[:-1, :] - u[1:, :])
        au[:-1, :] += vd
        au[1:, :] -= vd
    if w > 1:
        hd = -dx[:, :-1] * (u[:, :-1] - u[:, 1:])
        au[:, :-1] += hd
        au[:, 1:] -= hd
    b = dw * in_work
    b_norm = float(torch.linalg.norm(b).item())
    res_norm = float(torch.linalg.norm(au - b).item())
    return res_norm / max(b_norm, 1e-12)


def min_fgs_wls_gpu(
    in_map: "torch.Tensor",
    data_weight: "torch.Tensor",
    guidance: "torch.Tensor",
    lambda_val: float = 0.1,
    n_iters: int = 3,
    small_num: float = 1e-5,
) -> tuple["torch.Tensor", float, float, float]:
    """Matrix-free GPU Min et al. (TIP 2014) Fast Global Smoother using float64 PCR tridiagonal solver.

    Preserves exact MATLAB WLS gradient affinities, data-weight normalization, and top-row boundary condition.
    """
    t = _require_torch()
    t0 = time.perf_counter()

    in_work = in_map.to(torch.float64).clone()
    dw = data_weight.to(torch.float64).clone()
    g_gray = rgb2gray_matlab_torch(guidance.to(torch.float64))
    h, w = g_gray.shape

    dy = torch.zeros((h, w), device=g_gray.device, dtype=torch.float64)
    if h > 1:
        dy_diff = g_gray[1:, :] - g_gray[:-1, :]
        dy[:-1, :] = -float(lambda_val) / (dy_diff * dy_diff + float(small_num))

    dx = torch.zeros((h, w), device=g_gray.device, dtype=torch.float64)
    if w > 1:
        dx_diff = g_gray[:, 1:] - g_gray[:, :-1]
        dx[:, :-1] = -float(lambda_val) / (dx_diff * dx_diff + float(small_num))

    dw -= dw.min()
    dw /= dw.max() + float(small_num)

    # Top-row boundary condition matching wls_optimization.m lines 65-68
    rel_mask = dw[0, :] < 0.6
    if bool(torch.any(rel_mask).item()):
        in_row1 = torch.min(in_work, dim=0).values
        dw[0, rel_mask] = 0.8
        in_work[0, rel_mask] = in_row1[rel_mask]

    t_setup = time.perf_counter() - t0

    t1 = time.perf_counter()
    u = in_work.clone()

    if w > 1:
        dx_in = dx[:, :-1]
        west = torch.zeros((h, w), device=g_gray.device, dtype=torch.float64)
        west[:, 1:] = dx_in
        dx_sum = dx + west
        a_x = torch.zeros((h, w), device=g_gray.device, dtype=torch.float64)
        c_x = torch.zeros((h, w), device=g_gray.device, dtype=torch.float64)
    if h > 1:
        dy_in_t = dy[:-1, :].t().contiguous()
        north = torch.zeros((h, w), device=g_gray.device, dtype=torch.float64)
        north[1:, :] = dy[:-1, :]
        dy_sum_t = (dy + north).t().contiguous()
        dw_t = dw.t().contiguous()
        a_y = torch.zeros((w, h), device=g_gray.device, dtype=torch.float64)
        c_y = torch.zeros((w, h), device=g_gray.device, dtype=torch.float64)

    denom_scale = float(4.0 ** n_iters - 1.0)
    for it in range(n_iters):
        sc = 1.5 * float(4.0 ** (n_iters - 1 - it)) / max(denom_scale, 1.0)
        if w > 1:
            diag_x = torch.clamp(dw - sc * dx_sum, min=1e-15)
            off_x = sc * dx_in
            a_x[:, 1:] = off_x
            c_x[:, :-1] = off_x
            u = pcr_tridiag_solve_torch(a_x, diag_x, c_x, dw * u)
        if h > 1:
            diag_y = torch.clamp(dw_t - sc * dy_sum_t, min=1e-15)
            off_y = sc * dy_in_t
            a_y[:, 1:] = off_y
            c_y[:, :-1] = off_y
            u = pcr_tridiag_solve_torch(a_y, diag_y, c_y, dw_t * u.t().contiguous()).t().contiguous()

    t_solve = time.perf_counter() - t1
    rel_residual = wls_relative_residual_matrix_free_torch(u, in_work, dw, dx, dy)
    return u, rel_residual, t_setup, t_solve
