"""End-to-end PyTorch CUDA pipeline for C3HLM `gpu_fast` mode (Colab Tesla T4 / L4 target)."""

from __future__ import annotations

import math
import time
import warnings
from typing import TYPE_CHECKING

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

try:
    from .gpu_ops import (
        estimate_airlight_gpu,
        imadjust_matlab_torch,
        kmeans_2d_gpu,
        lab2srgb_icc_torch,
        min_fgs_wls_gpu,
        slic_gpu,
        srgb2lab_icc_torch,
    )
    from .resize_utils import matlab_imresize_size
    from .wls import WLSResult
except ImportError:
    from gpu_ops import (
        estimate_airlight_gpu,
        imadjust_matlab_torch,
        kmeans_2d_gpu,
        lab2srgb_icc_torch,
        min_fgs_wls_gpu,
        slic_gpu,
        srgb2lab_icc_torch,
    )
    from resize_utils import matlab_imresize_size
    from wls import WLSResult

if TYPE_CHECKING:
    from .core import C3HLMConfig, C3HLMResult


def resolve_gpu_device(device: str = "auto") -> "torch.device":
    """Resolve PyTorch device for `gpu_fast` mode without ever falling back to CPU PyAMG."""
    if torch is None:  # pragma: no cover
        raise ImportError(
            "PyTorch is not installed, so C3HLM `gpu_fast` mode cannot run. "
            "Install CUDA-enabled PyTorch (pre-installed on Google Colab)."
        ) from _TORCH_IMPORT_ERROR

    dev_str = (device or "auto").strip().lower()
    if dev_str in ("auto", "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "C3HLM `gpu_fast` mode requires a CUDA GPU, but `torch.cuda.is_available()` is False. "
                "Refusing to fall back silently to slow CPU PyAMG. "
                "Enable a GPU runtime in Google Colab (Runtime -> Change runtime type -> T4/L4 GPU), "
                "or explicitly use mode='fast' / mode='faithful' for CPU execution "
                "(or pass device='cpu' strictly for functional tensor testing)."
            )
        return torch.device("cuda")

    if dev_str.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested device {device!r}, but `torch.cuda.is_available()` is False. "
                "Refusing to fall back silently to CPU."
            )
        idx = int(dev_str.split(":", 1)[1])
        if idx < 0 or idx >= torch.cuda.device_count():
            raise RuntimeError(f"Requested CUDA device index {idx} out of range (count={torch.cuda.device_count()}).")
        return torch.device(dev_str)

    if dev_str == "cpu":
        warnings.warn(
            "Running `gpu_fast` tensor pipeline on device='cpu'. This is intended for functional verification only.",
            RuntimeWarning,
            stacklevel=2,
        )
        return torch.device("cpu")

    raise ValueError(f"Unsupported device specification: {device!r}; expected 'auto', 'cuda', 'cuda:N', or 'cpu'.")


def _sync_if_cuda(dev: "torch.device") -> None:
    if torch is not None and dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _hazen_quantiles_from_sorted(sorted_1d: "torch.Tensor", q_low: float, q_high: float) -> tuple[float, float]:
    """Exact MATLAB Hazen quantile ((i - 0.5) / n) computed in O(1) from an already-sorted 1D tensor."""
    n = int(sorted_1d.numel())
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        val = float(sorted_1d[0].item())
        return val, val

    def _interp(q: float) -> float:
        pos = max(0.0, min(float(n - 1), float(q) * n - 0.5))
        lo = int(math.floor(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        v0 = float(sorted_1d[lo].item())
        if hi == lo or frac == 0.0:
            return v0
        v1 = float(sorted_1d[hi].item())
        return v0 + frac * (v1 - v0)

    return _interp(q_low), _interp(q_high)


def c3hlm_restore_gpu(image: np.ndarray, config: "C3HLMConfig") -> "C3HLMResult":
    """Run the full C3HLM pipeline end-to-end on GPU (PyTorch CUDA)."""
    try:
        from .core import C3HLMResult, _peak_ru_maxrss_mb, _read_rss_mb, _read_vmhwm_mb
    except ImportError:
        from core import C3HLMResult, _peak_ru_maxrss_mb, _read_rss_mb, _read_vmhwm_mb

    dev = resolve_gpu_device(config.device)
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}")

    orig_h, orig_w = arr.shape[:2]
    proc_hw = matlab_imresize_size(orig_h, orig_w, config.max_size)
    params = config.resolved(proc_hw)

    rss_before = _read_rss_mb()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_all_0 = time.perf_counter()
    try:
        with torch.inference_mode():
            # Upload & downscale on GPU
            _sync_if_cuda(dev)
            t_down_0 = time.perf_counter()
            is_u8 = np.issubdtype(arr.dtype, np.integer)
            arr_contig = np.ascontiguousarray(arr)
            if is_u8:
                t_in = torch.from_numpy(arr_contig).to(device=dev, dtype=torch.float32) * (1.0 / 255.0)
            else:
                t_in = torch.from_numpy(arr_contig).to(device=dev, dtype=torch.float32).clamp_(0.0, 1.0)

            if proc_hw != (orig_h, orig_w):
                nchw = t_in.permute(2, 0, 1).unsqueeze(0)
                down = F.interpolate(
                    nchw, size=proc_hw, mode="bicubic", align_corners=False, antialias=True
                ).clamp_(0.0, 1.0)
                if is_u8:
                    down = torch.round(down * 255.0) / 255.0
                im_c = down.squeeze(0).permute(1, 2, 0).contiguous().to(torch.float64)
                del nchw, down
            else:
                im_c = t_in.to(torch.float64)
            del t_in, arr_contig
            _sync_if_cuda(dev)
            t_down = time.perf_counter() - t_down_0

            m, n, _ = im_c.shape
            mn_int = m * n

            # Stage 1: Dominant-channel Hazen quantile remap + rank-matched gain transfer
            t0 = time.perf_counter()
            sums = im_c.sum(dim=(0, 1))
            sum_r, sum_g, sum_b = float(sums[0].item()), float(sums[1].item()), float(sums[2].item())
            if sum_r > max(sum_g, sum_b):
                dom, others = 0, (1, 2)
            elif sum_g > max(sum_r, sum_b):
                dom, others = 1, (0, 2)
            else:
                dom, others = 2, (0, 1)

            max_1 = float(im_c.max().item())
            im_c_remap = im_c.clone()

            dom_flat = im_c[:, :, dom].reshape(-1)
            dom_sorted, order_dom = torch.sort(dom_flat, stable=True)
            q_low, q_high = _hazen_quantiles_from_sorted(dom_sorted, config.sat_level, 1.0 - config.sat_level)
            clipped = torch.clamp(dom_sorted, q_low, q_high)
            pmin = float(clipped[0].item())
            pmax = float(clipped[-1].item())
            denom = pmax - pmin
            if denom > 0.0:
                dom_remap_sorted = (clipped - pmin) / denom * max_1
            else:
                dom_remap_sorted = torch.zeros_like(clipped)

            gain = torch.where(
                dom_sorted != 0.0,
                dom_remap_sorted / torch.where(dom_sorted != 0.0, dom_sorted, torch.ones_like(dom_sorted)),
                torch.zeros_like(dom_sorted),
            )
            dom_out_flat = torch.empty_like(dom_flat)
            dom_out_flat[order_dom] = dom_remap_sorted
            im_c_remap[:, :, dom] = dom_out_flat.reshape(m, n)

            max_dom_remap = float(dom_remap_sorted[-1].item()) if mn_int > 0 else 0.0
            for other in others:
                other_flat = im_c[:, :, other].reshape(-1)
                other_sorted, order_other = torch.sort(other_flat, stable=True)
                max_other = float(other_sorted[-1].item()) if mn_int > 0 else 0.0
                a_ratio = (max_dom_remap / max_other) if max_other > 0.0 else 0.0
                other_out = torch.empty_like(other_flat)
                other_out[order_other] = other_sorted * gain * a_ratio
                im_c_remap[:, :, other] = other_out.reshape(m, n)

            im_c = im_c_remap
            _sync_if_cuda(dev)
            t_stage1 = time.perf_counter() - t0

            # Stage 2: Constrained color compensation
            t1 = time.perf_counter()
            sums2 = im_c.sum(dim=(0, 1))
            s_r, s_g, s_b = float(sums2[0].item()), float(sums2[1].item()), float(sums2[2].item())
            if s_g > s_r and s_g > s_b:
                dom2, others2 = 1, (0, 2)
            elif s_r > s_g and s_r > s_b:
                dom2, others2 = 0, (1, 2)
            else:
                dom2, others2 = 2, (0, 1)

            s_dom = float(sums2[dom2].item())
            dom_plane = im_c[:, :, dom2]
            mn_f = float(mn_int)
            alpha = config.color_alpha
            beta = config.color_beta
            thr = config.color_thr
            if s_dom > 0.0:
                for ch in others2:
                    s_ch = float(sums2[ch].item())
                    ratio = min(s_dom / s_ch, thr) if s_ch > 0.0 else thr
                    im_c[:, :, ch] = (
                        im_c[:, :, ch] * alpha
                        + (ratio - alpha - beta) * s_ch * dom_plane / s_dom
                        + beta * s_ch / mn_f
                    )

            max_im = float(im_c.max().item())
            if max_im > 0.0:
                im_c = im_c / max_im
            im_c = torch.clamp(im_c, 0.0, 1.0)
            _sync_if_cuda(dev)
            t_stage2 = time.perf_counter() - t1

            # Stage 3: GPU airlight estimation
            t2 = time.perf_counter()
            airlight_t, air_info = estimate_airlight_gpu(
                im_c,
                amin=config.airlight_amin,
                amax=config.airlight_amax,
                n_colors=config.airlight_n_colors,
                spacing=float(params["airlight_spacing"]),
                k_angles=config.airlight_k,
                thres=config.airlight_thres,
                chunk_size=max(config.airlight_chunk_size, 128),
            )
            _sync_if_cuda(dev)
            t_stage3 = time.perf_counter() - t2

            # Stage 4: Rotation + GPU SLIC + GPU K-Means++ + Transmission
            t3 = time.perf_counter()
            i_rota = torch.stack(
                (
                    torch.abs(airlight_t[0] - im_c[:, :, 0]),
                    torch.abs(airlight_t[1] - im_c[:, :, 2]),
                    torch.abs(airlight_t[2] - im_c[:, :, 1]),
                ),
                dim=2,
            )
            radius = torch.sqrt(torch.sum(i_rota * i_rota, dim=2))

            t_slic_0 = time.perf_counter()
            labels, raw_n_sp = slic_gpu(
                i_rota,
                n_segments=min(int(params["pixel_num"]), mn_int),
                compactness=config.slic_compactness,
                max_num_iter=int(params["slic_max_iter"]),
            )
            _sync_if_cuda(dev)
            t_slic = time.perf_counter() - t_slic_0

            labels_flat = labels.reshape(-1).to(torch.int64)
            sp_counts = torch.bincount(labels_flat, minlength=raw_n_sp)
            active_mask = sp_counts > 0
            if bool(torch.all(active_mask).item()):
                active_counts = sp_counts
                pixel_to_active = labels_flat
            else:
                remap_sp = torch.full((raw_n_sp,), -1, device=dev, dtype=torch.int64)
                active_ids = torch.nonzero(active_mask, as_tuple=False).reshape(-1)
                remap_sp[active_ids] = torch.arange(active_ids.numel(), device=dev, dtype=torch.int64)
                pixel_to_active = remap_sp[labels_flat]
                active_counts = sp_counts[active_mask]

            n_active_sp = int(active_counts.numel())
            acnt_f = active_counts.to(torch.float64)
            vec = torch.stack(
                (
                    torch.bincount(pixel_to_active, weights=i_rota[:, :, 0].reshape(-1), minlength=n_active_sp) / acnt_f,
                    torch.bincount(pixel_to_active, weights=i_rota[:, :, 1].reshape(-1), minlength=n_active_sp) / acnt_f,
                    torch.bincount(pixel_to_active, weights=i_rota[:, :, 2].reshape(-1), minlength=n_active_sp) / acnt_f,
                ),
                dim=1,
            )
            ab = srgb2lab_icc_torch(vec)[:, 1:3]

            t_km_0 = time.perf_counter()
            cluster_of_sp, k_eff, km_iters = kmeans_2d_gpu(
                ab,
                k=int(params["kmeans_k"]),
                max_iter=int(params["kmeans_max_iter"]),
                seed=config.seed,
            )
            _sync_if_cuda(dev)
            t_kmeans = time.perf_counter() - t_km_0

            t_pixels = cluster_of_sp[pixel_to_active].to(torch.int64)
            radius_flat = radius.reshape(-1)

            radius_max_cl = torch.zeros(k_eff, device=dev, dtype=torch.float64)
            radius_max_cl.scatter_reduce_(0, t_pixels, radius_flat, reduce="amax", include_self=False)

            cl_counts = torch.bincount(t_pixels, minlength=k_eff)
            cl_sum = torch.bincount(t_pixels, weights=radius_flat, minlength=k_eff)
            cl_mean = torch.where(
                cl_counts > 0,
                cl_sum / cl_counts.clamp(min=1).to(torch.float64),
                torch.zeros_like(cl_sum),
            )
            diff = radius_flat - cl_mean[t_pixels]
            cl_ssq = torch.bincount(t_pixels, weights=diff * diff, minlength=k_eff)
            gt1 = cl_counts > 1
            radius_std_cl = torch.where(
                gt1,
                torch.sqrt(cl_ssq / torch.clamp(cl_counts - 1, min=1).to(torch.float64)),
                torch.zeros_like(cl_sum),
            )

            radius_max_map = radius_max_cl[t_pixels].reshape(m, n)
            radius_std_map = radius_std_cl[t_pixels].reshape(m, n)

            std_max = float(radius_std_map.max().item())
            radius_std_weight = radius_std_map / std_max if std_max > 0.0 else torch.zeros_like(radius_std_map)

            a3 = airlight_t.view(1, 1, 3)
            ratio_a = torch.where(
                a3 > 0.0,
                im_c / torch.clamp(a3, min=1e-30),
                torch.full_like(im_c, float("inf")),
            )
            min_ratio = torch.min(ratio_a, dim=2).values
            min_ratio = torch.where(torch.isfinite(min_ratio), min_ratio, torch.zeros_like(min_ratio))
            trans_lower_bound = 1.0 - min_ratio

            transmission_est = torch.where(
                radius_max_map > 0.0,
                radius / torch.clamp(radius_max_map, min=1e-30),
                torch.zeros_like(radius),
            )
            transmission = torch.maximum(transmission_est, trans_lower_bound)
            _sync_if_cuda(dev)
            t_stage4 = time.perf_counter() - t3

            # Stage 5: GPU matrix-free float64 PCR Min-FGS WLS
            t5_0 = time.perf_counter()
            t_refined, wls_rel_res, wls_setup_s, wls_solve_s = min_fgs_wls_gpu(
                transmission,
                radius_std_weight,
                im_c,
                lambda_val=config.wls_lambda,
                n_iters=config.fgs_iters,
            )
            _sync_if_cuda(dev)
            t_wls_total = time.perf_counter() - t5_0

            # Stage 6: GPU Lab dehazing + imadjust + Prewitt sharpening + gamma
            t6_0 = time.perf_counter()
            lab = srgb2lab_icc_torch(im_c)
            air_l = srgb2lab_icc_torch(airlight_t.view(1, 1, 3))[0, 0, 0]
            l_restored = (lab[:, :, 0] - (1.0 - t_refined) * air_l) / torch.clamp(
                t_refined, min=config.min_transmission
            )
            l_min = float(l_restored.min().item())
            l_max = float(l_restored.max().item())
            if l_max > l_min:
                lab_l = (l_restored - l_min) / (l_max - l_min)
            else:
                lab_l = torch.zeros_like(l_restored)

            lab_l = imadjust_matlab_torch(lab_l) * 100.0
            p = F.pad(lab_l.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0).squeeze(0).squeeze(0)
            dx = (p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:])
            dy = (p[:-2, 2:] + p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + p[1:-1, :-2] + p[2:, :-2])
            lab[:, :, 0] = lab_l + config.sharpen_weight * torch.hypot(dx, dy)

            img_dehazed = lab2srgb_icc_torch(lab)
            img_restored = torch.pow(torch.clamp(img_dehazed, 0.0, 1.0), config.gamma)
            _sync_if_cuda(dev)
            t_stage6 = time.perf_counter() - t6_0

            # Upscale back on GPU & transfer final array to CPU
            t_up_0 = time.perf_counter()
            if config.keep_size and proc_hw != (orig_h, orig_w):
                up_in = img_restored.to(torch.float32).permute(2, 0, 1).unsqueeze(0)
                img_out_t = (
                    F.interpolate(up_in, size=(orig_h, orig_w), mode="bicubic", align_corners=False)
                    .clamp_(0.0, 1.0)
                    .squeeze(0)
                    .permute(1, 2, 0)
                    .contiguous()
                )
            else:
                img_out_t = torch.clamp(img_restored, 0.0, 1.0)

            if config.return_uint8:
                out_np = torch.round(img_out_t * 255.0).to(torch.uint8).cpu().numpy()
            else:
                out_np = img_out_t.to(torch.float64).cpu().numpy()

            airlight_np = airlight_t.cpu().numpy()
            _sync_if_cuda(dev)
            t_up = time.perf_counter() - t_up_0

    except Exception:
        if torch is not None and dev.type == "cuda":
            torch.cuda.empty_cache()
        raise

    t_total = time.perf_counter() - t_all_0

    cuda_peak_alloc_mb = None
    cuda_peak_res_mb = None
    device_name = "cpu"
    if dev.type == "cuda":
        cuda_peak_alloc_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
        cuda_peak_res_mb = float(torch.cuda.max_memory_reserved(dev)) / (1024.0 * 1024.0)
        device_name = torch.cuda.get_device_name(dev)

    wls_res = WLSResult(
        output=np.empty((0, 0), dtype=np.float64),
        solver=f"gpu_pcr_fgs_{config.fgs_iters}iter",
        iterations=config.fgs_iters,
        relative_residual=wls_rel_res,
        setup_time_s=wls_setup_s,
        solve_time_s=wls_solve_s,
        total_time_s=t_wls_total,
        num_unknowns=mn_int,
        nnz=5 * mn_int - 2 * (m + n),
        converged=True,
        amg_build_time_s=0.0,
    )

    timings = {
        "resize_down_s": t_down,
        "stage1_color_remap_s": t_stage1,
        "stage2_color_comp_s": t_stage2,
        "stage3_airlight_s": t_stage3,
        "stage3_quantize_s": float(air_info["quantize_time_s"]),
        "stage3_vote_s": float(air_info["vote_time_s"]),
        "stage4_slic_kmeans_trans_s": t_stage4,
        "stage4_slic_s": t_slic,
        "stage4_kmeans_s": t_kmeans,
        "stage5_wls_setup_s": wls_setup_s,
        "stage5_wls_amg_build_s": 0.0,
        "stage5_wls_solve_s": wls_solve_s,
        "stage5_wls_total_s": t_wls_total,
        "stage6_lab_enhance_s": t_stage6,
        "resize_up_s": t_up,
        "total_s": t_total,
    }
    memory_mb = {
        "rss_before_mb": rss_before,
        "rss_after_mb": _read_rss_mb(),
        "process_vmhwm_mb": _read_vmhwm_mb(),
        "process_ru_maxrss_mb": _peak_ru_maxrss_mb(),
        "tracemalloc_current_mb": None,
        "tracemalloc_peak_mb": None,
        "cuda_peak_allocated_mb": cuda_peak_alloc_mb,
        "cuda_peak_reserved_mb": cuda_peak_res_mb,
    }
    stats = {
        "device": device_name,
        "airlight_quant_clusters": int(air_info["num_clusters"]),
        "slic_superpixels": n_active_sp,
        "kmeans_clusters": k_eff,
        "kmeans_iterations": km_iters,
        "dominant_channel_stage1": dom,
        "dominant_channel_stage2": dom2,
    }

    return C3HLMResult(
        image=out_np,
        orig_hw=(orig_h, orig_w),
        proc_hw=proc_hw,
        airlight=airlight_np,
        mode=config.mode,
        wls=wls_res,
        timings_s=timings,
        memory_mb=memory_mb,
        stats=stats,
    )
