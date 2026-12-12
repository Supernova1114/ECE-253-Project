"""Core C3HLM restoration pipeline (faithful and fast modes) with telemetry."""

from __future__ import annotations

import os
import resource
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree
from skimage.segmentation import slic

try:
    from .airlight import estimate_airlight
    from .color_space import imadjust_matlab, lab2srgb_icc, srgb2lab_icc
    from .grayscale_remapping import grayscale_remapping
    from .resize_utils import matlab_imresize_size, resize_bicubic_float, resize_bicubic_uint8
    from .wls import WLSResult, wls_optimization
except ImportError:
    from airlight import estimate_airlight
    from color_space import imadjust_matlab, lab2srgb_icc, srgb2lab_icc
    from grayscale_remapping import grayscale_remapping
    from resize_utils import matlab_imresize_size, resize_bicubic_float, resize_bicubic_uint8
    from wls import WLSResult, wls_optimization


def _read_vmhwm_mb() -> float | None:
    """Read kernel-tracked high-water RSS (VmHWM) from /proc/self/status in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return None
    return None


def _read_rss_mb() -> float | None:
    """Read current RSS (VmRSS) from /proc/self/status in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return None
    return None


def _peak_ru_maxrss_mb() -> float:
    """Return resource.getrusage(RUSAGE_SELF).ru_maxrss in MiB (Linux reports KiB)."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


@dataclass
class C3HLMConfig:
    """Configuration for C3HLM restoration.

    Default `mode='faithful'` preserves all original MATLAB parameters and math.
    Approximate speedups (reduced superpixels/clusters, coarser airlight grid, FGS WLS)
    are only enabled when `mode='fast'` is explicitly selected.
    """

    mode: Literal["faithful", "fast", "gpu_fast"] = "faithful"
    device: str = "auto"
    max_size: int = 2048
    keep_size: bool = True

    # Stage 1 & 2
    sat_level: float = 0.001
    color_thr: float = 10.0
    color_alpha: float = 0.8
    color_beta: float = 0.2

    # Stage 3: Airlight estimation
    airlight_n_colors: int = 1000
    airlight_spacing: float | None = None
    airlight_k: int = 40
    airlight_thres: float = 0.01
    airlight_amin: tuple[float, float, float] = (0.0, 0.05, 0.1)
    airlight_amax: tuple[float, float, float] = (1.0, 1.0, 1.0)
    airlight_chunk_size: int = 32

    # Stage 4: Superpixels + 2D haze-line K-Means
    pixel_num: int | None = None
    slic_compactness: float = 10.0
    slic_max_iter: int | None = None
    kmeans_k: int | None = None
    kmeans_max_iter: int | None = None
    seed: int | None = 0

    # Stage 5: WLS optimization
    wls_lambda: float = 0.1
    wls_solver: str | None = None
    wls_tol: float = 1e-4
    wls_maxiter: int = 100
    amg_method: str = "smoothed_aggregation"
    fgs_iters: int = 3

    # Stage 6: Lab dehazing & radiometric correction
    min_transmission: float = 0.2
    sharpen_weight: float = 0.1
    gamma: float = 1.05

    # Output / Telemetry
    return_uint8: bool = False
    track_tracemalloc: bool = False

    def resolved(self, proc_hw: tuple[int, int]) -> dict:
        """Resolve mode-dependent parameters cleanly without mutating self."""
        if self.mode not in ("faithful", "fast", "gpu_fast"):
            raise ValueError(f"Unsupported mode {self.mode!r}; expected 'faithful', 'fast', or 'gpu_fast'")

        h, w = proc_hw
        if self.mode == "faithful":
            return {
                "airlight_spacing": 0.02 if self.airlight_spacing is None else self.airlight_spacing,
                "pixel_num": 50000 if self.pixel_num is None else self.pixel_num,
                "slic_max_iter": 10 if self.slic_max_iter is None else self.slic_max_iter,
                "kmeans_k": 2000 if self.kmeans_k is None else self.kmeans_k,
                "kmeans_max_iter": 100 if self.kmeans_max_iter is None else self.kmeans_max_iter,
                "wls_solver": "auto" if self.wls_solver is None else self.wls_solver,
            }

        if self.mode == "gpu_fast":
            return {
                "airlight_spacing": 0.02 if self.airlight_spacing is None else self.airlight_spacing,
                "pixel_num": 20000 if self.pixel_num is None else self.pixel_num,
                "slic_max_iter": 6 if self.slic_max_iter is None else self.slic_max_iter,
                "kmeans_k": 1000 if self.kmeans_k is None else self.kmeans_k,
                "kmeans_max_iter": 30 if self.kmeans_max_iter is None else self.kmeans_max_iter,
                "wls_solver": "gpu_pcr_fgs" if self.wls_solver is None else self.wls_solver,
            }

        # Explicit CPU `fast` mode defaults
        auto_pix = min(10000, max(1500, (h * w) // 250))
        return {
            "airlight_spacing": 0.04 if self.airlight_spacing is None else self.airlight_spacing,
            "pixel_num": auto_pix if self.pixel_num is None else self.pixel_num,
            "slic_max_iter": 10 if self.slic_max_iter is None else self.slic_max_iter,
            "kmeans_k": 500 if self.kmeans_k is None else self.kmeans_k,
            "kmeans_max_iter": 100 if self.kmeans_max_iter is None else self.kmeans_max_iter,
            "wls_solver": "fgs" if self.wls_solver is None else self.wls_solver,
        }


@dataclass
class C3HLMResult:
    image: np.ndarray  # float64 in [0, 1], shape (H, W, 3)
    orig_hw: tuple[int, int]
    proc_hw: tuple[int, int]
    airlight: np.ndarray
    mode: str
    wls: WLSResult
    timings_s: dict[str, float] = field(default_factory=dict)
    memory_mb: dict[str, float | None] = field(default_factory=dict)
    stats: dict[str, int | float | str] = field(default_factory=dict)

    def summary_dict(self) -> dict:
        return {
            "mode": self.mode,
            "orig_hw": list(self.orig_hw),
            "proc_hw": list(self.proc_hw),
            "airlight": [float(v) for v in self.airlight],
            "wls_solver": self.wls.solver,
            "wls_iterations": self.wls.iterations,
            "wls_relative_residual": self.wls.relative_residual,
            "wls_converged": self.wls.converged,
            "wls_num_unknowns": self.wls.num_unknowns,
            "wls_nnz": self.wls.nnz,
            "timings_s": dict(self.timings_s),
            "memory_mb": dict(self.memory_mb),
            "stats": dict(self.stats),
        }


def kmeans_2d_ckdtree(
    ab: np.ndarray,
    k: int,
    max_iter: int = 100,
    seed: int | None = 0,
) -> tuple[np.ndarray, int, int]:
    """Exact 2D K-Means++ + Lloyd's iterations accelerated with scipy.spatial.cKDTree.

    Replaces MATLAB's O(N * K * iters) brute-force kmeans(ab, 2000) with O(N * log(K) * iters)
    exact Euclidean nearest-neighbor search in 2D.
    """
    pts = np.ascontiguousarray(ab, dtype=np.float64)
    n_pts = pts.shape[0]
    if n_pts == 0:
        raise ValueError("Cannot cluster 0 superpixel points")

    k_eff = min(max(1, int(k)), n_pts)
    if k_eff == 1:
        return np.zeros(n_pts, dtype=np.int32), 1, 0

    rng = np.random.default_rng(seed)

    # K-Means++ initialization (exact squared Euclidean distances in 2D)
    x0 = pts[:, 0]
    y0 = pts[:, 1]
    centers = np.empty((k_eff, 2), dtype=np.float64)

    first_idx = int(rng.integers(n_pts))
    centers[0] = pts[first_idx]
    dx = x0 - centers[0, 0]
    dy = y0 - centers[0, 1]
    min_d2 = dx * dx + dy * dy

    filled = 1
    for i in range(1, k_eff):
        cdf = np.cumsum(min_d2)
        total = float(cdf[-1])
        if total <= 0.0:
            break
        target = rng.random() * total
        idx = int(np.searchsorted(cdf, target, side="right"))
        if idx >= n_pts:
            idx = n_pts - 1
        centers[i] = pts[idx]
        filled = i + 1
        if i + 1 < k_eff:
            dx = x0 - centers[i, 0]
            dy = y0 - centers[i, 1]
            d2 = dx * dx + dy * dy
            np.minimum(min_d2, d2, out=min_d2)

    if filled < k_eff:
        centers = centers[:filled]
        k_eff = filled

    prev_labels = np.full(n_pts, -1, dtype=np.int32)
    labels = np.zeros(n_pts, dtype=np.int32)
    iters_done = 0

    for it in range(1, max_iter + 1):
        iters_done = it
        tree = cKDTree(centers)
        dists, q_labels = tree.query(pts, workers=-1)
        labels = np.asarray(q_labels, dtype=np.int32)

        if np.array_equal(labels, prev_labels):
            break
        prev_labels = labels

        counts = np.bincount(labels, minlength=k_eff)
        sum_x = np.bincount(labels, weights=x0, minlength=k_eff)
        sum_y = np.bincount(labels, weights=y0, minlength=k_eff)

        non_empty = counts > 0
        centers[non_empty, 0] = sum_x[non_empty] / counts[non_empty]
        centers[non_empty, 1] = sum_y[non_empty] / counts[non_empty]

        # Singleton empty-cluster recovery: move empty centroid to point farthest from its center
        if not np.all(non_empty):
            empty_ids = np.flatnonzero(~non_empty)
            far_order = np.argsort(dists)[::-1]
            for pos, cid in enumerate(empty_ids):
                centers[cid] = pts[far_order[pos % n_pts]]

    # Compact cluster labels cleanly in case duplicates remained identical
    return labels, k_eff, iters_done


def cccblshl_core(img: np.ndarray, config: C3HLMConfig | None = None) -> C3HLMResult:
    """Run the core C3HLM restoration algorithm at the given image resolution."""
    cfg = config if config is not None else C3HLMConfig()
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {img.shape}")

    m, n, _ = img.shape
    params = cfg.resolved((m, n))

    # Stage 1: Normalize + dominant-channel Grayscale_remapping + rank-matched gain transfer
    t0 = time.perf_counter()
    is_u8 = (img.dtype == np.uint8)
    if np.issubdtype(img.dtype, np.integer):
        im_c = img.astype(np.float64) / 255.0
    else:
        im_c = np.clip(img.astype(np.float64), 0.0, 1.0)

    sums = np.sum(im_c, axis=(0, 1))
    sum_r, sum_g, sum_b = float(sums[0]), float(sums[1]), float(sums[2])

    if sum_r > max(sum_g, sum_b):
        dom = 0
        others = (1, 2)
    elif sum_g > max(sum_r, sum_b):
        dom = 1
        others = (0, 2)
    else:
        dom = 2
        others = (0, 1)

    im_c_remap = grayscale_remapping(im_c, sat_level=cfg.sat_level, channels=(dom,))

    dom_orig_flat = im_c[:, :, dom].ravel()
    dom_remap_flat = im_c_remap[:, :, dom].ravel()
    sort_src_dom = img[:, :, dom].ravel() if is_u8 else dom_orig_flat
    order_dom = np.argsort(sort_src_dom, kind="stable")

    dom_orig_sorted = dom_orig_flat[order_dom]
    dom_remap_sorted = dom_remap_flat[order_dom]
    gain = np.divide(
        dom_remap_sorted,
        dom_orig_sorted,
        out=np.zeros(m * n, dtype=np.float64),
        where=dom_orig_sorted != 0.0,
    )
    max_dom_remap = float(dom_remap_sorted.max()) if m * n > 0 else 0.0

    for other in others:
        other_flat = im_c[:, :, other].ravel()
        max_other = float(other_flat.max()) if m * n > 0 else 0.0
        a_ratio = (max_dom_remap / max_other) if max_other > 0.0 else 0.0
        sort_src_other = img[:, :, other].ravel() if is_u8 else other_flat
        order_other = np.argsort(sort_src_other, kind="stable")
        updated_flat = np.empty(m * n, dtype=np.float64)
        updated_flat[order_other] = other_flat[order_other] * gain * a_ratio
        im_c_remap[:, :, other] = updated_flat.reshape(m, n)

    im_c = im_c_remap
    t_stage1 = time.perf_counter() - t0

    # Stage 2: Constrained color compensation
    t1 = time.perf_counter()
    sums2 = np.sum(im_c, axis=(0, 1))
    s_r, s_g, s_b = float(sums2[0]), float(sums2[1]), float(sums2[2])

    if s_g > s_r and s_g > s_b:
        dom2, others2 = 1, (0, 2)
    elif s_r > s_g and s_r > s_b:
        dom2, others2 = 0, (1, 2)
    else:
        dom2, others2 = 2, (0, 1)

    s_dom = float(sums2[dom2])
    dom_plane = im_c[:, :, dom2]
    mn = float(m * n)
    alpha = cfg.color_alpha
    beta = cfg.color_beta
    thr = cfg.color_thr

    if s_dom > 0.0:
        for ch in others2:
            s_ch = float(sums2[ch])
            ratio = min(s_dom / s_ch, thr) if s_ch > 0.0 else thr
            im_c[:, :, ch] = (
                im_c[:, :, ch] * alpha
                + (ratio - alpha - beta) * s_ch * dom_plane / s_dom
                + beta * s_ch / mn
            )

    max_im = float(im_c.max())
    if max_im > 0.0:
        im_c = im_c / max_im
    im_c = np.clip(im_c, 0.0, 1.0)
    t_stage2 = time.perf_counter() - t1

    # Stage 3: Airlight estimation
    t2 = time.perf_counter()
    airlight, air_info = estimate_airlight(
        im_c,
        amin=cfg.airlight_amin,
        amax=cfg.airlight_amax,
        n_colors=cfg.airlight_n_colors,
        spacing=params["airlight_spacing"],
        k_angles=cfg.airlight_k,
        thres=cfg.airlight_thres,
        chunk_size=cfg.airlight_chunk_size,
    )
    t_stage3 = time.perf_counter() - t2

    # Stage 4: Color space rotation + SLIC superpixels + 2D haze-line K-Means + transmission
    t3 = time.perf_counter()
    # Exact simplification of RT * [R; G; B; 1] with Rx(90), Ry(-180), translation A:
    # [A_R - R, A_G - B, A_B - G], then abs(...)
    i_rota = np.empty_like(im_c)
    i_rota[:, :, 0] = np.abs(airlight[0] - im_c[:, :, 0])
    i_rota[:, :, 1] = np.abs(airlight[1] - im_c[:, :, 2])
    i_rota[:, :, 2] = np.abs(airlight[2] - im_c[:, :, 1])

    radius = np.sqrt(np.sum(i_rota * i_rota, axis=2))

    t_slic_0 = time.perf_counter()
    n_seg_target = min(int(params["pixel_num"]), m * n)
    labels = slic(
        i_rota,
        n_segments=n_seg_target,
        compactness=cfg.slic_compactness,
        max_num_iter=int(params["slic_max_iter"]),
        sigma=0,
        convert2lab=True,
        enforce_connectivity=True,
        start_label=0,
        channel_axis=-1,
    )
    t_slic = time.perf_counter() - t_slic_0

    labels_flat = np.asarray(labels, dtype=np.int32).ravel()
    raw_n_sp = int(labels_flat.max()) + 1
    sp_counts = np.bincount(labels_flat, minlength=raw_n_sp)
    active_mask = sp_counts > 0

    if np.all(active_mask):
        active_counts = sp_counts
        pixel_to_active = labels_flat
    else:
        remap_sp = np.full(raw_n_sp, -1, dtype=np.int32)
        active_ids = np.flatnonzero(active_mask)
        remap_sp[active_ids] = np.arange(len(active_ids), dtype=np.int32)
        pixel_to_active = remap_sp[labels_flat]
        active_counts = sp_counts[active_mask]

    n_active_sp = int(active_counts.shape[0])
    vec = np.empty((n_active_sp, 3), dtype=np.float64)
    for ch in range(3):
        ch_sum = np.bincount(pixel_to_active, weights=i_rota[:, :, ch].ravel(), minlength=n_active_sp)
        vec[:, ch] = ch_sum / active_counts

    vec_lab = srgb2lab_icc(vec)
    ab = vec_lab[:, 1:3]

    t_km_0 = time.perf_counter()
    cluster_of_sp, k_eff, km_iters = kmeans_2d_ckdtree(
        ab,
        k=int(params["kmeans_k"]),
        max_iter=int(params["kmeans_max_iter"]),
        seed=cfg.seed,
    )
    t_kmeans = time.perf_counter() - t_km_0

    t_pixels = cluster_of_sp[pixel_to_active]
    radius_flat = radius.ravel()

    radius_max_cl = np.zeros(k_eff, dtype=np.float64)
    np.maximum.at(radius_max_cl, t_pixels, radius_flat)

    cl_counts = np.bincount(t_pixels, minlength=k_eff)
    cl_sum = np.bincount(t_pixels, weights=radius_flat, minlength=k_eff)
    cl_mean = np.divide(cl_sum, cl_counts, out=np.zeros(k_eff, dtype=np.float64), where=cl_counts > 0)
    diff = radius_flat - cl_mean[t_pixels]
    cl_ssq = np.bincount(t_pixels, weights=diff * diff, minlength=k_eff)

    radius_std_cl = np.zeros(k_eff, dtype=np.float64)
    gt1 = cl_counts > 1
    radius_std_cl[gt1] = np.sqrt(cl_ssq[gt1] / (cl_counts[gt1] - 1.0))

    radius_max_map = radius_max_cl[t_pixels].reshape(m, n)
    radius_std_map = radius_std_cl[t_pixels].reshape(m, n)

    std_max = float(radius_std_map.max())
    radius_std_weight = (
        radius_std_map / std_max if std_max > 0.0 else np.zeros((m, n), dtype=np.float64)
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_a = im_c / airlight[None, None, :]
        min_ratio = np.nanmin(ratio_a, axis=2)
    min_ratio = np.where(np.isfinite(min_ratio), min_ratio, 0.0)
    trans_lower_bound = 1.0 - min_ratio

    transmission_est = np.divide(
        radius,
        radius_max_map,
        out=np.zeros_like(radius),
        where=radius_max_map > 0.0,
    )
    transmission = np.fmax(transmission_est, trans_lower_bound)
    t_stage4 = time.perf_counter() - t3

    # Stage 5: WLS transmission optimization
    wls_res = wls_optimization(
        transmission,
        radius_std_weight,
        im_c,
        lambda_val=cfg.wls_lambda,
        solver=params["wls_solver"],
        tol=cfg.wls_tol,
        maxiter=cfg.wls_maxiter,
        amg_method=cfg.amg_method,
        fgs_iters=cfg.fgs_iters,
    )
    t_refined = wls_res.output

    # Stage 6: Lab L-channel haze inversion, imadjust, Prewitt sharpening, and gamma
    t5 = time.perf_counter()
    lab = srgb2lab_icc(im_c)
    air_lab = srgb2lab_icc(airlight.reshape(1, 1, 3))
    air_l = float(air_lab[0, 0, 0])

    L_restored = (lab[:, :, 0] - (1.0 - t_refined) * air_l) / np.maximum(
        t_refined, cfg.min_transmission
    )
    l_min = float(L_restored.min())
    l_max = float(L_restored.max())
    if l_max > l_min:
        lab_l = (L_restored - l_min) / (l_max - l_min)
    else:
        lab_l = np.zeros_like(L_restored)

    lab_l = imadjust_matlab(lab_l) * 100.0

    # Zero-padded Prewitt correlation matching MATLAB filter2(H1/H2, Lab_l)
    p = np.pad(lab_l, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    dx = (p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:])
    dy = (p[:-2, 2:] + p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + p[1:-1, :-2] + p[2:, :-2])

    lab_l = lab_l + cfg.sharpen_weight * np.hypot(dx, dy)
    lab[:, :, 0] = lab_l

    img_dehazed = lab2srgb_icc(lab)
    img_restored = np.clip(img_dehazed, 0.0, 1.0) ** cfg.gamma
    t_stage6 = time.perf_counter() - t5

    timings = {
        "stage1_color_remap_s": t_stage1,
        "stage2_color_comp_s": t_stage2,
        "stage3_airlight_s": t_stage3,
        "stage3_quantize_s": float(air_info["quantize_time_s"]),
        "stage3_vote_s": float(air_info["vote_time_s"]),
        "stage4_slic_kmeans_trans_s": t_stage4,
        "stage4_slic_s": t_slic,
        "stage4_kmeans_s": t_kmeans,
        "stage5_wls_setup_s": wls_res.setup_time_s,
        "stage5_wls_amg_build_s": wls_res.amg_build_time_s,
        "stage5_wls_solve_s": wls_res.solve_time_s,
        "stage5_wls_total_s": wls_res.total_time_s,
        "stage6_lab_enhance_s": t_stage6,
    }
    stats = {
        "device": "cpu",
        "airlight_quant_clusters": int(air_info["num_clusters"]),
        "slic_superpixels": n_active_sp,
        "kmeans_clusters": k_eff,
        "kmeans_iterations": km_iters,
        "dominant_channel_stage1": dom,
        "dominant_channel_stage2": dom2,
    }

    return C3HLMResult(
        image=img_restored,
        orig_hw=(m, n),
        proc_hw=(m, n),
        airlight=airlight,
        mode=cfg.mode,
        wls=wls_res,
        timings_s=timings,
        stats=stats,
    )


def c3hlm_restore(image: np.ndarray, config: C3HLMConfig | None = None) -> C3HLMResult:
    """Full C3HLM entry point including max_size downscale, keep_size upscale, and memory telemetry."""
    cfg = config if config is not None else C3HLMConfig()
    if cfg.mode == "gpu_fast":
        try:
            from .gpu_core import c3hlm_restore_gpu
        except ImportError:
            from gpu_core import c3hlm_restore_gpu
        return c3hlm_restore_gpu(image, cfg)

    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}")

    orig_h, orig_w = arr.shape[:2]
    proc_hw = matlab_imresize_size(orig_h, orig_w, cfg.max_size)

    rss_before = _read_rss_mb()
    if cfg.track_tracemalloc:
        tracemalloc.start()

    t_all_0 = time.perf_counter()
    t_down_0 = t_all_0
    if proc_hw != (orig_h, orig_w):
        if np.issubdtype(arr.dtype, np.integer):
            work_img = resize_bicubic_uint8(arr.astype(np.uint8, copy=False), proc_hw)
        else:
            work_img = resize_bicubic_float(arr, proc_hw)
    else:
        work_img = arr
    t_down = time.perf_counter() - t_down_0

    res = cccblshl_core(work_img, config=cfg)

    t_up_0 = time.perf_counter()
    out_img = np.clip(np.real(res.image), 0.0, 1.0)
    if cfg.keep_size and proc_hw != (orig_h, orig_w):
        out_img = resize_bicubic_float(out_img, (orig_h, orig_w))
    if cfg.return_uint8:
        out_img = np.rint(np.clip(out_img, 0.0, 1.0) * 255.0).astype(np.uint8)
    t_up = time.perf_counter() - t_up_0
    t_total = time.perf_counter() - t_all_0

    tm_current_mb = None
    tm_peak_mb = None
    if cfg.track_tracemalloc:
        cur_b, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        tm_current_mb = cur_b / (1024.0 * 1024.0)
        tm_peak_mb = peak_b / (1024.0 * 1024.0)

    rss_after = _read_rss_mb()
    vmhwm = _read_vmhwm_mb()
    ru_maxrss = _peak_ru_maxrss_mb()

    res.image = out_img
    res.orig_hw = (orig_h, orig_w)
    res.proc_hw = proc_hw
    res.timings_s["resize_down_s"] = t_down
    res.timings_s["resize_up_s"] = t_up
    res.timings_s["total_s"] = t_total
    res.memory_mb = {
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "process_vmhwm_mb": vmhwm,
        "process_ru_maxrss_mb": ru_maxrss,
        "tracemalloc_current_mb": tm_current_mb,
        "tracemalloc_peak_mb": tm_peak_mb,
    }
    return res


def CCCBLSHL(
    image: np.ndarray,
    mode: Literal["faithful", "fast", "gpu_fast"] = "faithful",
    max_size: int = 2048,
    keep_size: bool = True,
    device: str = "auto",
    **kwargs,
) -> np.ndarray:
    """Convenience functional API mirroring MATLAB's CCCBLSHL(Input)."""
    cfg = C3HLMConfig(mode=mode, device=device, max_size=max_size, keep_size=keep_size, **kwargs)
    return c3hlm_restore(image, cfg).image
