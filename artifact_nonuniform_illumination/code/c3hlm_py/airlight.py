"""Python port of estimate_airlight.m (Berman et al., ICCP 2017) with Wu color quantization & chunked Hough voting."""

from __future__ import annotations

import heapq
import math
import time
from typing import Sequence

import numpy as np


def _box_sum(arr: np.ndarray, r0: int, r1: int, g0: int, g1: int, b0: int, b1: int) -> float:
    """Query 3D prefix-sum table `arr` of shape (33, 33, 33) over half-open box [r0,r1) x [g0,g1) x [b0,b1)."""
    return float(
        arr[r1, g1, b1]
        - arr[r1, g1, b0]
        - arr[r1, g0, b1]
        + arr[r1, g0, b0]
        - arr[r0, g1, b1]
        + arr[r0, g1, b0]
        + arr[r0, g0, b1]
        - arr[r0, g0, b0]
    )


def _best_cut_along_axis(
    wt: np.ndarray,
    mr: np.ndarray,
    mg: np.ndarray,
    mb: np.ndarray,
    box: tuple[int, int, int, int, int, int],
    axis: int,
    whole_w: float,
    whole_r: float,
    whole_g: float,
    whole_b: float,
) -> tuple[float, int | None]:
    """Find cut maximizing between-cluster variance along `axis` in `box`."""
    r0, r1, g0, g1, b0, b1 = box
    if axis == 0:
        if r1 - r0 <= 1:
            return -1.0, None
        s = slice(r0 + 1, r1)
        hw = (wt[s, g1, b1] - wt[s, g1, b0] - wt[s, g0, b1] + wt[s, g0, b0]) - (
            wt[r0, g1, b1] - wt[r0, g1, b0] - wt[r0, g0, b1] + wt[r0, g0, b0]
        )
        hr = (mr[s, g1, b1] - mr[s, g1, b0] - mr[s, g0, b1] + mr[s, g0, b0]) - (
            mr[r0, g1, b1] - mr[r0, g1, b0] - mr[r0, g0, b1] + mr[r0, g0, b0]
        )
        hg = (mg[s, g1, b1] - mg[s, g1, b0] - mg[s, g0, b1] + mg[s, g0, b0]) - (
            mg[r0, g1, b1] - mg[r0, g1, b0] - mg[r0, g0, b1] + mg[r0, g0, b0]
        )
        hb = (mb[s, g1, b1] - mb[s, g1, b0] - mb[s, g0, b1] + mb[s, g0, b0]) - (
            mb[r0, g1, b1] - mb[r0, g1, b0] - mb[r0, g0, b1] + mb[r0, g0, b0]
        )
        offset = r0 + 1
    elif axis == 1:
        if g1 - g0 <= 1:
            return -1.0, None
        s = slice(g0 + 1, g1)
        hw = (wt[r1, s, b1] - wt[r1, s, b0] - wt[r0, s, b1] + wt[r0, s, b0]) - (
            wt[r1, g0, b1] - wt[r1, g0, b0] - wt[r0, g0, b1] + wt[r0, g0, b0]
        )
        hr = (mr[r1, s, b1] - mr[r1, s, b0] - mr[r0, s, b1] + mr[r0, s, b0]) - (
            mr[r1, g0, b1] - mr[r1, g0, b0] - mr[r0, g0, b1] + mr[r0, g0, b0]
        )
        hg = (mg[r1, s, b1] - mg[r1, s, b0] - mg[r0, s, b1] + mg[r0, s, b0]) - (
            mg[r1, g0, b1] - mg[r1, g0, b0] - mg[r0, g0, b1] + mg[r0, g0, b0]
        )
        hb = (mb[r1, s, b1] - mb[r1, s, b0] - mb[r0, s, b1] + mb[r0, s, b0]) - (
            mb[r1, g0, b1] - mb[r1, g0, b0] - mb[r0, g0, b1] + mb[r0, g0, b0]
        )
        offset = g0 + 1
    else:
        if b1 - b0 <= 1:
            return -1.0, None
        s = slice(b0 + 1, b1)
        hw = (wt[r1, g1, s] - wt[r1, g0, s] - wt[r0, g1, s] + wt[r0, g0, s]) - (
            wt[r1, g1, b0] - wt[r1, g0, b0] - wt[r0, g1, b0] + wt[r0, g0, b0]
        )
        hr = (mr[r1, g1, s] - mr[r1, g0, s] - mr[r0, g1, s] + mr[r0, g0, s]) - (
            mr[r1, g1, b0] - mr[r1, g0, b0] - mr[r0, g1, b0] + mr[r0, g0, b0]
        )
        hg = (mg[r1, g1, s] - mg[r1, g0, s] - mg[r0, g1, s] + mg[r0, g0, s]) - (
            mg[r1, g1, b0] - mg[r1, g0, b0] - mg[r0, g1, b0] + mg[r0, g0, b0]
        )
        hb = (mb[r1, g1, s] - mb[r1, g0, s] - mb[r0, g1, s] + mb[r0, g0, s]) - (
            mb[r1, g1, b0] - mb[r1, g0, b0] - mb[r0, g1, b0] + mb[r0, g0, b0]
        )
        offset = b0 + 1

    rem_w = whole_w - hw
    valid = (hw > 0.0) & (rem_w > 0.0)
    if not np.any(valid):
        return -1.0, None

    rem_r = whole_r - hr
    rem_g = whole_g - hg
    rem_b = whole_b - hb

    score = np.full(hw.shape, -1.0, dtype=np.float64)
    score[valid] = (
        (hr[valid] ** 2 + hg[valid] ** 2 + hb[valid] ** 2) / hw[valid]
        + (rem_r[valid] ** 2 + rem_g[valid] ** 2 + rem_b[valid] ** 2) / rem_w[valid]
    )
    best_idx = int(np.argmax(score))
    return float(score[best_idx]), offset + best_idx


def _box_variance(
    wt: np.ndarray, mr: np.ndarray, mg: np.ndarray, mb: np.ndarray, m2: np.ndarray,
    box: tuple[int, int, int, int, int, int],
) -> float:
    """Compute weighted color variance inside `box`."""
    w = _box_sum(wt, *box)
    if w <= 0.0:
        return 0.0
    sr = _box_sum(mr, *box)
    sg = _box_sum(mg, *box)
    sb = _box_sum(mb, *box)
    sm2 = _box_sum(m2, *box)
    var = sm2 - (sr * sr + sg * sg + sb * sb) / w
    return float(max(0.0, var))


def _wu_split_from_hists(
    wt_hist: np.ndarray,
    mr_hist: np.ndarray,
    mg_hist: np.ndarray,
    mb_hist: np.ndarray,
    m2_hist: np.ndarray,
    total_pixels: int,
    n_colors: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Wu minimum-variance box splitting from 32x32x32 5-bit RGB histogram tables."""
    def _prefix_3d(h: np.ndarray) -> np.ndarray:
        p = np.pad(h, ((1, 0), (1, 0), (1, 0)), mode="constant", constant_values=0.0)
        np.cumsum(p, axis=0, out=p)
        np.cumsum(p, axis=1, out=p)
        np.cumsum(p, axis=2, out=p)
        return p

    wt = _prefix_3d(wt_hist.reshape(32, 32, 32))
    mr = _prefix_3d(mr_hist.reshape(32, 32, 32))
    mg = _prefix_3d(mg_hist.reshape(32, 32, 32))
    mb = _prefix_3d(mb_hist.reshape(32, 32, 32))
    m2 = _prefix_3d(m2_hist.reshape(32, 32, 32))

    root = (0, 32, 0, 32, 0, 32)
    root_var = _box_variance(wt, mr, mg, mb, m2, root)

    heap: list[tuple[float, tuple[int, int, int, int, int, int]]] = [(-root_var, root)]
    leaves: list[tuple[int, int, int, int, int, int]] = []

    while heap and (len(heap) + len(leaves)) < n_colors:
        _neg_var, box = heapq.heappop(heap)
        r0, r1, g0, g1, b0, b1 = box
        if (r1 - r0 <= 1) and (g1 - g0 <= 1) and (b1 - b0 <= 1):
            leaves.append(box)
            continue

        whole_w = _box_sum(wt, *box)
        whole_r = _box_sum(mr, *box)
        whole_g = _box_sum(mg, *box)
        whole_b = _box_sum(mb, *box)

        best_score = -1.0
        best_axis = -1
        best_cut: int | None = None
        for axis in (0, 1, 2):
            score, cut = _best_cut_along_axis(
                wt, mr, mg, mb, box, axis, whole_w, whole_r, whole_g, whole_b
            )
            if cut is not None and score > best_score:
                best_score = score
                best_axis = axis
                best_cut = cut

        if best_cut is None:
            leaves.append(box)
            continue

        if best_axis == 0:
            box1 = (r0, best_cut, g0, g1, b0, b1)
            box2 = (best_cut, r1, g0, g1, b0, b1)
        elif best_axis == 1:
            box1 = (r0, r1, g0, best_cut, b0, b1)
            box2 = (r0, r1, best_cut, g1, b0, b1)
        else:
            box1 = (r0, r1, g0, g1, b0, best_cut)
            box2 = (r0, r1, g0, g1, best_cut, b1)

        for child in (box1, box2):
            cw = _box_sum(wt, *child)
            if cw > 0.0:
                cvar = _box_variance(wt, mr, mg, mb, m2, child)
                cr0, cr1, cg0, cg1, cb0, cb1 = child
                if cvar > 0.0 and ((cr1 - cr0 > 1) or (cg1 - cg0 > 1) or (cb1 - cb0 > 1)):
                    heapq.heappush(heap, (-cvar, child))
                else:
                    leaves.append(child)

    all_boxes = leaves + [b for _, b in heap]

    pts = []
    weights = []
    for box in all_boxes:
        w = _box_sum(wt, *box)
        if w > 0.0:
            sr = _box_sum(mr, *box)
            sg = _box_sum(mg, *box)
            sb = _box_sum(mb, *box)
            pts.append((sr / w, sg / w, sb / w))
            weights.append(w / float(total_pixels))

    points = np.asarray(pts, dtype=np.float64)
    points_weight = np.asarray(weights, dtype=np.float64)
    # Sort deterministically by quantized RGB so cluster ordering does not introduce jitter
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
    return points[order], points_weight[order]


def quantize_wu_min_variance(img: np.ndarray, n_colors: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Wu minimum-variance color quantization into at most `n_colors` clusters.

    Replaces MATLAB's `rgb2ind(img, N)` (which uses Orchard-Bouman / minimum-variance quantization
    and has no direct Pillow equivalent beyond 256 colors).

    Returns
    -------
    points : (P, 3) float64
        Cluster centroid colors in [0, 1].
    points_weight : (P,) float64
        Normalized pixel count weights summing to 1.0.
    """
    arr_f = np.asarray(img)
    if arr_f.ndim != 3 or arr_f.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) image, got {arr_f.shape}")
    total_pixels = arr_f.shape[0] * arr_f.shape[1]
    if total_pixels == 0:
        raise ValueError("Empty image")

    if arr_f.dtype == np.uint8:
        u8 = arr_f
        arr32 = u8.astype(np.float32) * np.float32(1.0 / 255.0)
    else:
        arr32 = np.clip(arr_f.astype(np.float32, copy=False), 0.0, 1.0)
        u8 = np.clip(np.rint(arr32 * 255.0), 0, 255).astype(np.uint8)

    q_flat = (
        ((u8[:, :, 0].ravel().astype(np.int32) >> 3) << 10)
        | ((u8[:, :, 1].ravel().astype(np.int32) >> 3) << 5)
        | (u8[:, :, 2].ravel().astype(np.int32) >> 3)
    )

    r_flat = arr32[:, :, 0].ravel()
    g_flat = arr32[:, :, 1].ravel()
    b_flat = arr32[:, :, 2].ravel()

    wt_hist = np.bincount(q_flat, minlength=32768).astype(np.float64)
    mr_hist = np.bincount(q_flat, weights=r_flat, minlength=32768)
    mg_hist = np.bincount(q_flat, weights=g_flat, minlength=32768)
    mb_hist = np.bincount(q_flat, weights=b_flat, minlength=32768)
    m2_val = r_flat * r_flat + g_flat * g_flat + b_flat * b_flat
    m2_hist = np.bincount(q_flat, weights=m2_val, minlength=32768)

    return _wu_split_from_hists(
        wt_hist, mr_hist, mg_hist, mb_hist, m2_hist, total_pixels=total_pixels, n_colors=n_colors
    )


def generate_a_vals(avals1: np.ndarray, avals2: np.ndarray) -> np.ndarray:
    """Match MATLAB generate_Avals: lexicographic Cartesian product (avals1 outer, avals2 inner)."""
    a1 = np.repeat(avals1, len(avals2))
    a2 = np.tile(avals2, len(avals1))
    return np.column_stack((a1, a2))


def vote_2d_chunked(
    points_2d: np.ndarray,
    points_weight: np.ndarray,
    directions: np.ndarray,
    a_all: np.ndarray,
    thres: float,
    chunk_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Block-vectorized exact implementation of vote_2D in estimate_airlight.m.

    Processes candidate airlight rows `a_all` in blocks of `chunk_size` to avoid allocating the
    full (n_A, n_points, n_directions) boolean tensor while remaining mathematically identical.
    """
    n_a = a_all.shape[0]
    n_pts = points_2d.shape[0]
    n_dirs = directions.shape[0]

    scores = np.zeros(n_a, dtype=np.float64)
    if n_pts == 0 or n_a == 0 or n_dirs == 0:
        return (a_all[0] if n_a > 0 else np.zeros(2)), scores

    # dist = dx * directions[:, 1] - dy * directions[:, 0]
    dir_mat = np.vstack((directions[:, 1], -directions[:, 0]))  # shape (2, n_dirs)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    two_thres = 2.0 * thres

    for start in range(0, n_a, chunk_size):
        end = min(start + chunk_size, n_a)
        bsz = end - start
        a_blk = a_all[start:end]  # (bsz, 2)

        dx = a_blk[:, 0:1] - points_2d[None, :, 0]  # (bsz, n_pts)
        dy = a_blk[:, 1:2] - points_2d[None, :, 1]  # (bsz, n_pts)
        valid = (dx > 0.0) & (dy > 0.0)

        r = np.hypot(dx, dy)
        limit = two_thres * (r * inv_sqrt2 + 1.0)

        dxy = np.stack((dx, dy), axis=-1).reshape(bsz * n_pts, 2)
        dist = np.abs((dxy @ dir_mat).reshape(bsz, n_pts, n_dirs))

        votes = valid[:, :, None] & (dist < limit[:, :, None])
        dir_ok = votes.sum(axis=1) >= 2  # (bsz, n_dirs)
        pt_ok = np.any(votes & dir_ok[:, None, :], axis=2)  # (bsz, n_pts)

        pw_dist = points_weight[None, :] * (5.0 * np.exp(-r) + 1.0)
        scores[start:end] = np.sum(np.where(pt_ok, pw_dist, 0.0), axis=1)

    best_idx = int(np.argmax(scores))
    return a_all[best_idx], scores


def _matlab_colon_range(start: float, step: float, stop: float) -> np.ndarray:
    """Construct start:step:stop matching MATLAB endpoint tolerance."""
    if step <= 0.0 or stop < start:
        return np.empty(0, dtype=np.float64)
    count = int(math.floor((stop - start) / step + 1e-12)) + 1
    return start + np.arange(count, dtype=np.float64) * step


def estimate_airlight(
    img: np.ndarray,
    amin: float | Sequence[float] = (0.0, 0.05, 0.1),
    amax: float | Sequence[float] = (1.0, 1.0, 1.0),
    n_colors: int = 1000,
    spacing: float = 0.02,
    k_angles: int = 40,
    thres: float = 0.01,
    chunk_size: int = 32,
) -> tuple[np.ndarray, dict]:
    """Estimate 3D global airlight via 3x2D Hough voting on quantized haze-lines."""
    if np.isscalar(amin):
        amin_vec = (float(amin), float(amin), float(amin))
    else:
        amin_vec = (float(amin[0]), float(amin[1]), float(amin[2]))

    if np.isscalar(amax):
        amax_vec = (float(amax), float(amax), float(amax))
    else:
        amax_vec = (float(amax[0]), float(amax[1]), float(amax[2]))

    t0 = time.perf_counter()
    points, points_weight = quantize_wu_min_variance(img, n_colors=n_colors)
    t_quant = time.perf_counter() - t0

    t1 = time.perf_counter()
    angle_list = np.linspace(0.0, math.pi, k_angles, dtype=np.float64)[:-1]
    directions = np.column_stack((np.sin(angle_list), np.cos(angle_list)))

    arange_r = _matlab_colon_range(amin_vec[0], spacing, amax_vec[0])
    arange_g = _matlab_colon_range(amin_vec[1], spacing, amax_vec[1])
    arange_b = _matlab_colon_range(amin_vec[2], spacing, amax_vec[2])

    _, avote_rg = vote_2d_chunked(
        points[:, 0:2], points_weight, directions, generate_a_vals(arange_r, arange_g), thres, chunk_size
    )
    _, avote_gb = vote_2d_chunked(
        points[:, 1:3], points_weight, directions, generate_a_vals(arange_g, arange_b), thres, chunk_size
    )
    _, avote_rb = vote_2d_chunked(
        points[:, [0, 2]], points_weight, directions, generate_a_vals(arange_r, arange_b), thres, chunk_size
    )

    max_val = max(float(avote_rg.max()), float(avote_gb.max()), float(avote_rb.max()))
    if max_val <= 0.0:
        max_val = 1.0

    rg_grid = (avote_rg / max_val).reshape(len(arange_r), len(arange_g))
    gb_grid = (avote_gb / max_val).reshape(len(arange_g), len(arange_b))
    rb_grid = (avote_rb / max_val).reshape(len(arange_r), len(arange_b))

    avote_all = rg_grid[:, :, None] * rb_grid[:, None, :] * gb_grid[None, :, :]
    # Match MATLAB max(AvoteAll(:)) column-major tie-breaking
    flat_f = avote_all.ravel(order="F")
    best_flat = int(np.argmax(flat_f))
    idx_r, idx_g, idx_b = np.unravel_index(best_flat, avote_all.shape, order="F")
    a_out = np.array([arange_r[idx_r], arange_g[idx_g], arange_b[idx_b]], dtype=np.float64)
    t_vote = time.perf_counter() - t1

    info = {
        "quantize_time_s": t_quant,
        "vote_time_s": t_vote,
        "num_clusters": int(points.shape[0]),
        "grid_shape": (len(arange_r), len(arange_g), len(arange_b)),
    }
    return a_out, info
