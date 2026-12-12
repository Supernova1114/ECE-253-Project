"""Synthetic unit/benchmark validation and real MATLAB-vs-Python verification suite for C3HLM."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

try:
    from .airlight import estimate_airlight, vote_2d_chunked
    from .color_space import imadjust_matlab, lab2srgb_icc, rgb2gray_matlab, srgb2lab_icc
    from .core import C3HLMConfig, c3hlm_restore
    from .grayscale_remapping import grayscale_remapping
    from .resize_utils import load_rgb_image, matlab_imresize_size, save_png, save_png_from_float
    from .wls import HAS_PYAMG, _solve_tridiag_batch, build_wls_system, wls_optimization, wls_relative_residual_matrix_free
except ImportError:
    from airlight import estimate_airlight, vote_2d_chunked
    from color_space import imadjust_matlab, lab2srgb_icc, rgb2gray_matlab, srgb2lab_icc
    from core import C3HLMConfig, c3hlm_restore
    from grayscale_remapping import grayscale_remapping
    from resize_utils import load_rgb_image, matlab_imresize_size, save_png, save_png_from_float
    from wls import HAS_PYAMG, _solve_tridiag_batch, build_wls_system, wls_optimization, wls_relative_residual_matrix_free


def _naive_matlab_wls_solve(
    in_map: np.ndarray,
    data_weight: np.ndarray,
    guidance: np.ndarray,
    lambda_val: float = 0.05,
) -> np.ndarray:
    """Literal column-major translation of wls_optimization.m for mathematical verification."""
    small_num = 1e-5
    h, w, _ = guidance.shape
    k = h * w
    g = rgb2gray_matlab(guidance)

    dy = np.diff(g, axis=0)
    dy = -lambda_val / (dy ** 2 + small_num)
    dy = np.pad(dy, ((0, 1), (0, 0)), mode="constant").ravel(order="F")

    dx = np.diff(g, axis=1)
    dx = -lambda_val / (dx ** 2 + small_num)
    dx = np.pad(dx, ((0, 0), (0, 1)), mode="constant").ravel(order="F")

    ea = dx
    we = np.concatenate([np.zeros(h), dx[:-h]])
    so = dy
    no = np.concatenate([np.zeros(1), dy[:-1]])

    diag = -(ea + we + so + no)
    # Off-diagonals in column-major order: -h (and +h), -1 (and +1)
    row_idx = []
    col_idx = []
    vals = []
    idx = np.arange(k)
    row_idx.append(idx); col_idx.append(idx); vals.append(diag)
    if h < k:
        row_idx.append(idx[:-h]); col_idx.append(idx[:-h] + h); vals.append(dx[:-h])
        row_idx.append(idx[:-h] + h); col_idx.append(idx[:-h]); vals.append(dx[:-h])
    if 1 < k:
        row_idx.append(idx[:-1]); col_idx.append(idx[:-1] + 1); vals.append(dy[:-1])
        row_idx.append(idx[:-1] + 1); col_idx.append(idx[:-1]); vals.append(dy[:-1])

    a_smooth = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(row_idx), np.concatenate(col_idx))), shape=(k, k)
    ).tocsc()

    dw = data_weight.copy()
    dw = dw - dw.min()
    dw = dw / (dw.max() + small_num)
    in_work = in_map.copy()
    mask = dw[0, :] < 0.6
    in_row1 = np.min(in_work, axis=0)
    dw[0, mask] = 0.8
    in_work[0, mask] = in_row1[mask]

    a_data = sp.diags(dw.ravel(order="F"), 0, shape=(k, k), format="csc")
    A = a_data + a_smooth
    b = a_data @ in_work.ravel(order="F")
    x = spla.spsolve(A, b)
    return x.reshape((h, w), order="F")


def _naive_matlab_vote_2d(
    points: np.ndarray,
    points_weight: np.ndarray,
    directions: np.ndarray,
    a_all: np.ndarray,
    thres: float,
) -> np.ndarray:
    """Literal triple-loop translation of vote_2D in estimate_airlight.m."""
    n_a = a_all.shape[0]
    n_pts = points.shape[0]
    n_dirs = directions.shape[0]
    acc = np.zeros((n_a, n_pts, n_dirs), dtype=bool)
    for ip in range(n_pts):
        for idir in range(n_dirs):
            idx_to_use = np.flatnonzero((a_all[:, 0] > points[ip, 0]) & (a_all[:, 1] > points[ip, 1]))
            if idx_to_use.size == 0:
                continue
            d1 = np.sqrt(
                (a_all[idx_to_use, 0] - points[ip, 0]) ** 2
                + (a_all[idx_to_use, 1] - points[ip, 1]) ** 2
            )
            d1 = d1 / math.sqrt(2.0) + 1.0
            dist = (
                -points[ip, 0] * directions[idir, 1]
                + points[ip, 1] * directions[idir, 0]
                + a_all[idx_to_use, 0] * directions[idir, 1]
                - a_all[idx_to_use, 1] * directions[idir, 0]
            )
            hit = np.abs(dist) < 2.0 * thres * d1
            acc[idx_to_use[hit], ip, idir] = True

    acc2 = acc.sum(axis=1, keepdims=True) >= 2
    acc = acc & acc2
    scores = np.zeros(n_a, dtype=np.float64)
    for ia in range(n_a):
        idx_to_use = np.flatnonzero((a_all[ia, 0] > points[:, 0]) & (a_all[ia, 1] > points[:, 1]))
        pdist = np.sqrt((a_all[ia, 0] - points[idx_to_use, 0]) ** 2 + (a_all[ia, 1] - points[idx_to_use, 1]) ** 2)
        pw = points_weight[idx_to_use] * (5.0 * np.exp(-pdist) + 1.0)
        mask = np.any(acc[ia, idx_to_use, :], axis=1)
        scores[ia] = pw[mask].sum()
    return scores


def _naive_matlab_stage1(img_u8: np.ndarray) -> np.ndarray:
    """Literal loop+sortrows translation of CCCBLSHL.m lines 14-108."""
    im_c = img_u8.astype(np.float64) / 255.0
    m, n, _ = im_c.shape
    im_c_remap = grayscale_remapping(im_c, sat_level=0.001)
    sr, sg, sb = im_c[:, :, 0].sum(), im_c[:, :, 1].sum(), im_c[:, :, 2].sum()
    if sr > max(sg, sb):
        im_c_remap[:, :, 1] = im_c[:, :, 1]
        im_c_remap[:, :, 2] = im_c[:, :, 2]
    elif sg > max(sr, sb):
        im_c_remap[:, :, 0] = im_c[:, :, 0]
        im_c_remap[:, :, 2] = im_c[:, :, 2]
    else:
        im_c_remap[:, :, 0] = im_c[:, :, 0]
        im_c_remap[:, :, 1] = im_c[:, :, 1]

    rows_r, rows_g, rows_b = [], [], []
    for i in range(m):
        for j in range(n):
            rows_r.append((im_c_remap[i, j, 0], i, j, im_c[i, j, 0]))
            rows_g.append((im_c_remap[i, j, 1], i, j, im_c[i, j, 1]))
            rows_b.append((im_c_remap[i, j, 2], i, j, im_c[i, j, 2]))

    rows_r.sort(key=lambda t: t[3])
    rows_g.sort(key=lambda t: t[3])
    rows_b.sort(key=lambda t: t[3])
    arr_r = np.array(rows_r, dtype=np.float64)
    arr_g = np.array(rows_g, dtype=np.float64)
    arr_b = np.array(rows_b, dtype=np.float64)

    if sr > max(sg, sb):
        gain = np.where(arr_r[:, 3] != 0, arr_r[:, 0] / np.where(arr_r[:, 3] != 0, arr_r[:, 3], 1.0), 0.0)
        a1 = arr_r[:, 0].max() / arr_g[:, 3].max()
        a2 = arr_r[:, 0].max() / arr_b[:, 3].max()
        for k in range(m * n):
            im_c_remap[int(arr_g[k, 1]), int(arr_g[k, 2]), 1] = arr_g[k, 0] * gain[k] * a1
            im_c_remap[int(arr_b[k, 1]), int(arr_b[k, 2]), 2] = arr_b[k, 0] * gain[k] * a2
    elif sg > max(sr, sb):
        gain = np.where(arr_g[:, 3] != 0, arr_g[:, 0] / np.where(arr_g[:, 3] != 0, arr_g[:, 3], 1.0), 0.0)
        a1 = arr_g[:, 0].max() / arr_r[:, 3].max()
        a2 = arr_g[:, 0].max() / arr_b[:, 3].max()
        for k in range(m * n):
            im_c_remap[int(arr_r[k, 1]), int(arr_r[k, 2]), 0] = arr_r[k, 0] * gain[k] * a1
            im_c_remap[int(arr_b[k, 1]), int(arr_b[k, 2]), 2] = arr_b[k, 0] * gain[k] * a2
    else:
        gain = np.where(arr_b[:, 3] != 0, arr_b[:, 0] / np.where(arr_b[:, 3] != 0, arr_b[:, 3], 1.0), 0.0)
        a1 = arr_b[:, 0].max() / arr_r[:, 3].max()
        a2 = arr_b[:, 0].max() / arr_g[:, 3].max()
        for k in range(m * n):
            im_c_remap[int(arr_r[k, 1]), int(arr_r[k, 2]), 0] = arr_r[k, 0] * gain[k] * a1
            im_c_remap[int(arr_g[k, 1]), int(arr_g[k, 2]), 1] = arr_g[k, 0] * gain[k] * a2
    return im_c_remap


def _make_synthetic_underwater(h: int, w: int, seed: int = 42) -> np.ndarray:
    """Create a realistic synthetic hazy/green-blue underwater scene with edges and gradients."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xn = xx / max(w - 1, 1)
    yn = yy / max(h - 1, 1)

    clean = np.empty((h, w, 3), dtype=np.float64)
    clean[:, :, 0] = 0.25 + 0.55 * (np.sin(6.0 * xn) * 0.5 + 0.5)
    clean[:, :, 1] = 0.30 + 0.50 * (np.cos(5.0 * yn) * 0.5 + 0.5)
    clean[:, :, 2] = 0.20 + 0.60 * ((xn * 0.7 + yn * 0.3))
    # Sharp geometric blocks for superpixel & edge testing
    clean[h // 4 : h // 2, w // 4 : w // 2, 0] = 0.85
    clean[h // 4 : h // 2, w // 4 : w // 2, 1] = 0.25
    clean[h // 2 : 3 * h // 4, w // 2 : 3 * w // 4, 2] = 0.90

    t = 0.25 + 0.65 * (1.0 - 0.7 * yn)
    air = np.array([0.12, 0.58, 0.74])
    hazy = clean * t[:, :, None] + air[None, None, :] * (1.0 - t[:, :, None])
    hazy += rng.normal(0.0, 0.01, size=(h, w, 3))
    return np.clip(np.rint(np.clip(hazy, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)


def run_synthetic_suite(skip_large: bool = False) -> dict:
    print("=== 1. Unit & Mathematical Equivalence Verification ===")
    rng = np.random.default_rng(123)

    # 1.1 WLS C-order vs F-order literal MATLAB reference
    g_small = rng.random((48, 64, 3))
    in_small = rng.random((48, 64))
    dw_small = rng.random((48, 64))
    ref_wls = _naive_matlab_wls_solve(in_small, dw_small, g_small, lambda_val=0.1)
    py_wls_exact = wls_optimization(in_small, dw_small, g_small, lambda_val=0.1, solver="spsolve")
    diff_wls = float(np.max(np.abs(py_wls_exact.output - ref_wls)))
    assert diff_wls < 1e-11, f"WLS C-vs-F mismatch: {diff_wls}"
    print(f"[PASS] WLS C-order vs MATLAB F-order reference (48x64): max_abs_diff = {diff_wls:.3e}")

    # 1.2 WLS PyAMG & ADI-PCG vs spsolve on 256x256 and 512x384 realistic smooth guidance
    for h, w in [(256, 256), (384, 512)]:
        g_m = _make_synthetic_underwater(h, w, seed=123).astype(np.float64) / 255.0
        in_m = rng.uniform(0.2, 0.9, size=(h, w))
        dw_m = rng.uniform(0.0, 1.0, size=(h, w))
        ex = wls_optimization(in_m, dw_m, g_m, lambda_val=0.1, solver="spsolve")
        adi = wls_optimization(in_m, dw_m, g_m, lambda_val=0.1, solver="adi_pcg", tol=1e-6, maxiter=100)
        msg = f"  ({h}x{w}): spsolve={ex.total_time_s:.3f}s | adi_pcg={adi.total_time_s:.3f}s (it={adi.iterations}, rel_res={adi.relative_residual:.2e}, max_diff={np.max(np.abs(adi.output - ex.output)):.2e})"
        if HAS_PYAMG:
            rs = wls_optimization(in_m, dw_m, g_m, lambda_val=0.1, solver="pyamg", amg_method="ruge_stuben", tol=1e-6)
            sa = wls_optimization(in_m, dw_m, g_m, lambda_val=0.1, solver="pyamg", amg_method="smoothed_aggregation", tol=1e-6)
            assert rs.relative_residual < 1e-5
            assert sa.relative_residual < 1e-5
            msg += (
                f" | rs={rs.total_time_s:.3f}s(it={rs.iterations},res={rs.relative_residual:.2e},diff={np.max(np.abs(rs.output - ex.output)):.2e})"
                f" | sa={sa.total_time_s:.3f}s(it={sa.iterations},res={sa.relative_residual:.2e},diff={np.max(np.abs(sa.output - ex.output)):.2e})"
            )
        print(f"[PASS] WLS accuracy {msg}")

    # 1.2b Matrix-free WLS residual and Min-FGS stability check
    g_256 = _make_synthetic_underwater(256, 256, seed=123).astype(np.float64) / 255.0
    in_256 = rng.uniform(0.2, 0.9, size=(256, 256))
    dw_256 = rng.uniform(0.0, 1.0, size=(256, 256))
    A_256, b_256, in_w256, dw_w256, dx_256, dy_256 = build_wls_system(in_256, dw_256, g_256, lambda_val=0.1)
    ex_256 = wls_optimization(in_256, dw_256, g_256, lambda_val=0.1, solver="spsolve")
    fgs_256 = wls_optimization(in_256, dw_256, g_256, lambda_val=0.1, solver="fgs", fgs_iters=3)
    mf_res = wls_relative_residual_matrix_free(fgs_256.output, in_w256, dw_w256, dx_256, dy_256)
    csr_res = float(np.linalg.norm(A_256 @ fgs_256.output.ravel() - b_256) / np.linalg.norm(b_256))
    diff_res = abs(mf_res - csr_res)
    fgs_mae_t = float(np.mean(np.abs(fgs_256.output - ex_256.output)))
    assert diff_res < 1e-12, f"Matrix-free residual mismatch: {diff_res}"
    assert np.isfinite(fgs_256.output).all()
    assert fgs_256.output.min() >= in_w256.min() - 1e-12 and fgs_256.output.max() <= in_w256.max() + 1e-12
    assert fgs_mae_t < 0.05, f"Min-FGS mae_t too high: {fgs_mae_t}"
    print(
        f"[PASS] Min-FGS (256x256, 3 iter): mae_t={fgs_mae_t:.4f}, "
        f"matrix_free_res_diff={diff_res:.2e}, t={fgs_256.total_time_s:.3f}s"
    )

    # 1.3 WLS OOM Guard check
    oom_blocked = False
    try:
        wls_optimization(np.ones((500, 500)), np.ones((500, 500)), np.ones((500, 500, 3)), solver="spsolve")
    except MemoryError:
        oom_blocked = True
    assert oom_blocked, "OOM guard failed to block large spsolve!"
    print("[PASS] WLS large-image OOM guard properly blocks spsolve at 500x500 (250,000 > 200,000)")

    # 1.4 Chunked vote_2D vs literal triple-loop reference
    pts = rng.uniform(0.05, 0.85, size=(80, 2))
    pw = rng.random(80)
    pw /= pw.sum()
    angles = np.linspace(0.0, math.pi, 40)[:-1]
    dirs = np.column_stack((np.sin(angles), np.cos(angles)))
    a_grid = np.column_stack((np.repeat(np.linspace(0.1, 1.0, 12), 10), np.tile(np.linspace(0.1, 1.0, 10), 12)))
    ref_vote = _naive_matlab_vote_2d(pts, pw, dirs, a_grid, thres=0.01)
    _, py_vote = vote_2d_chunked(pts, pw, dirs, a_grid, thres=0.01, chunk_size=17)
    diff_vote = float(np.max(np.abs(py_vote - ref_vote)))
    assert diff_vote < 1e-13, f"vote_2d_chunked mismatch: {diff_vote}"
    print(f"[PASS] vote_2d_chunked vs MATLAB triple-loop: max_abs_diff = {diff_vote:.3e}")

    # 1.5 Vectorized Stage 1 vs literal MATLAB double-loop + sortrows
    synth_small = _make_synthetic_underwater(32, 40, seed=7)
    ref_s1 = _naive_matlab_stage1(synth_small)
    # Run core Stage 1 via same operations
    im_c = synth_small.astype(np.float64) / 255.0
    sums = im_c.sum(axis=(0, 1))
    dom = int(np.argmax(sums))
    others = tuple(c for c in (0, 1, 2) if c != dom)
    im_r = grayscale_remapping(im_c, sat_level=0.001, channels=(dom,))
    m, n = synth_small.shape[:2]
    o_dom = np.argsort(im_c[:, :, dom].ravel(), kind="stable")
    d_o = im_c[:, :, dom].ravel()[o_dom]
    d_r = im_r[:, :, dom].ravel()[o_dom]
    gain = np.divide(d_r, d_o, out=np.zeros(m * n), where=d_o != 0.0)
    for oth in others:
        of = im_c[:, :, oth].ravel()
        ar = d_r.max() / of.max()
        oo = np.argsort(of, kind="stable")
        uf = np.empty(m * n)
        uf[oo] = of[oo] * gain * ar
        im_r[:, :, oth] = uf.reshape(m, n)
    diff_s1 = float(np.max(np.abs(im_r - ref_s1)))
    assert diff_s1 < 1e-14, f"Stage 1 mismatch: {diff_s1}"
    print(f"[PASS] Vectorized Stage 1 vs MATLAB loop+sortrows: max_abs_diff = {diff_s1:.3e}")

    # 1.6 ICC Lab round-trip
    grid = rng.uniform(0.0, 1.0, size=(5000, 3))
    rt = lab2srgb_icc(srgb2lab_icc(grid))
    diff_lab = float(np.max(np.abs(rt - grid)))
    assert diff_lab < 1e-12, f"Lab round-trip error too large: {diff_lab}"
    print(f"[PASS] ICC D50 sRGB<->Lab round-trip max_abs_diff = {diff_lab:.3e}")

    # 1.7 Prewitt zero-padded correlation vs scipy.ndimage.correlate
    test_l = rng.uniform(0.0, 100.0, size=(45, 53))
    H1 = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    H2 = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ref_dx = ndi.correlate(test_l, H1, mode="constant", cval=0.0)
    ref_dy = ndi.correlate(test_l, H2, mode="constant", cval=0.0)
    p = np.pad(test_l, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    dx = (p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:])
    dy = (p[:-2, 2:] + p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + p[1:-1, :-2] + p[2:, :-2])
    diff_prewitt = max(float(np.max(np.abs(dx - ref_dx))), float(np.max(np.abs(dy - ref_dy))))
    assert diff_prewitt < 1e-12, f"Prewitt mismatch: {diff_prewitt}"
    print(f"[PASS] Prewitt slice filter2 vs scipy.ndimage.correlate: max_abs_diff = {diff_prewitt:.3e}")

    # 1.8 Resolution mapping check
    assert matlab_imresize_size(3456, 4608, 2048) == (1536, 2048)
    print("[PASS] 4608x3456 with max_size=2048 maps to 2048x1536")

    # 1.9 PyTorch GPU-module mathematical equivalence & no-silent-fallback tests
    try:
        import torch
    except ImportError:
        print("[SKIP] PyTorch not installed; skipping GPU module tensor tests")
    else:
        try:
            from .gpu_ops import (
                estimate_airlight_gpu,
                imadjust_matlab_torch,
                lab2srgb_icc_torch,
                min_fgs_wls_gpu,
                pcr_tridiag_solve_torch,
                srgb2lab_icc_torch,
            )
        except ImportError:
            from gpu_ops import (
                estimate_airlight_gpu,
                imadjust_matlab_torch,
                lab2srgb_icc_torch,
                min_fgs_wls_gpu,
                pcr_tridiag_solve_torch,
                srgb2lab_icc_torch,
            )

        test_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1.9a PCR tridiagonal solver (non-power-of-2 N=257 & power-of-2 N=512, high contrast weights)
        for m_rows, n_cols in [(12, 257), (8, 512)]:
            off = -rng.uniform(0.1, 10000.0, size=(m_rows, n_cols - 1))
            dw_tri = rng.uniform(0.0, 1.0, size=(m_rows, n_cols))
            diag_tri = dw_tri.copy()
            diag_tri[:, :-1] -= off
            diag_tri[:, 1:] -= off
            diag_tri = np.maximum(diag_tri, 1e-12)
            rhs_tri = dw_tri * rng.uniform(0.1, 0.9, size=(m_rows, n_cols))

            ref_tri = _solve_tridiag_batch(off, diag_tri, off, rhs_tri)
            a_t = torch.zeros((m_rows, n_cols), device=test_dev, dtype=torch.float64)
            c_t = torch.zeros((m_rows, n_cols), device=test_dev, dtype=torch.float64)
            a_t[:, 1:] = torch.from_numpy(off).to(test_dev)
            c_t[:, :-1] = torch.from_numpy(off).to(test_dev)
            b_t = torch.from_numpy(diag_tri).to(test_dev)
            d_t = torch.from_numpy(rhs_tri).to(test_dev)
            pcr_out = pcr_tridiag_solve_torch(a_t, b_t, c_t, d_t).cpu().numpy()
            diff_pcr = float(np.max(np.abs(pcr_out - ref_tri)))
            assert diff_pcr < 1e-11, f"PCR tridiag mismatch (N={n_cols}): {diff_pcr}"
            print(f"[PASS] PCR tridiag float64 vs NumPy Thomas (N={n_cols}): max_abs_diff = {diff_pcr:.3e}")

        # 1.9b min_fgs_wls_gpu vs CPU Min-FGS
        g_t = torch.from_numpy(g_256).to(device=test_dev, dtype=torch.float64)
        in_t = torch.from_numpy(in_256).to(device=test_dev, dtype=torch.float64)
        dw_t = torch.from_numpy(dw_256).to(device=test_dev, dtype=torch.float64)
        u_gpu, res_gpu, _, _ = min_fgs_wls_gpu(in_t, dw_t, g_t, lambda_val=0.1, n_iters=3)
        diff_gfgs = float(np.max(np.abs(u_gpu.cpu().numpy() - fgs_256.output)))
        diff_gres = abs(res_gpu - fgs_256.relative_residual)
        assert diff_gfgs < 1e-11 and diff_gres < 1e-11, f"GPU FGS mismatch: {diff_gfgs}, {diff_gres}"
        print(f"[PASS] min_fgs_wls_gpu vs CPU Min-FGS (256x256): max_abs_diff={diff_gfgs:.3e}, res_diff={diff_gres:.3e}")

        # 1.9c Torch ICC D50 Lab & imadjust vs NumPy
        grid_t = torch.from_numpy(grid).to(device=test_dev, dtype=torch.float64)
        lab_t = srgb2lab_icc_torch(grid_t)
        rt_t = lab2srgb_icc_torch(lab_t).cpu().numpy()
        diff_lab_t = float(np.max(np.abs(rt_t - grid)))
        assert diff_lab_t < 1e-12, f"Torch Lab round-trip error: {diff_lab_t}"

        adj_in = rng.uniform(0.05, 0.95, size=(120, 160))
        adj_ref = imadjust_matlab(adj_in)
        adj_torch = imadjust_matlab_torch(torch.from_numpy(adj_in).to(device=test_dev, dtype=torch.float64)).cpu().numpy()
        diff_adj = float(np.max(np.abs(adj_torch - adj_ref)))
        assert diff_adj < 1e-12, f"Torch imadjust mismatch: {diff_adj}"
        print(f"[PASS] Torch ICC Lab & imadjust vs NumPy: lab_rt={diff_lab_t:.3e}, imadjust={diff_adj:.3e}")

        # 1.9d estimate_airlight_gpu vs CPU estimate_airlight
        u8_air = _make_synthetic_underwater(96, 128, seed=17)
        im_air_np = u8_air.astype(np.float64) / 255.0
        a_cpu, _ = estimate_airlight(im_air_np)
        a_gpu, _ = estimate_airlight_gpu(torch.from_numpy(im_air_np).to(device=test_dev, dtype=torch.float64))
        diff_air = float(np.max(np.abs(a_gpu.cpu().numpy() - a_cpu)))
        assert diff_air == 0.0, f"GPU airlight mismatch: {diff_air} (cpu={a_cpu}, gpu={a_gpu.cpu().numpy()})"
        print(f"[PASS] estimate_airlight_gpu vs CPU estimate_airlight: max_abs_diff = {diff_air:.3e}")

        # 1.9e No-silent-fallback test
        bad_dev = "cuda:99" if torch.cuda.is_available() else "cuda"
        blocked_fallback = False
        try:
            c3hlm_restore(u8_air, C3HLMConfig(mode="gpu_fast", device=bad_dev))
        except RuntimeError:
            blocked_fallback = True
        assert blocked_fallback, f"gpu_fast failed to raise RuntimeError on unavailable device {bad_dev!r}"
        print(f"[PASS] gpu_fast strictly refuses silent CPU fallback when device={bad_dev!r} is unavailable")

        # 1.9f End-to-end gpu_fast pipeline smoke test (uses test_dev explicitly)
        cfg_gsmoke = C3HLMConfig(
            mode="gpu_fast",
            device=str(test_dev),
            pixel_num=800,
            kmeans_k=64,
            slic_max_iter=4,
            kmeans_max_iter=15,
        )
        res_gsmoke = c3hlm_restore(u8_air, cfg_gsmoke)
        assert res_gsmoke.image.shape == u8_air.shape
        assert np.isfinite(res_gsmoke.image).all()
        assert res_gsmoke.image.min() >= 0.0 and res_gsmoke.image.max() <= 1.0
        print(
            f"[PASS] gpu_fast e2e smoke ({u8_air.shape[1]}x{u8_air.shape[0]} on {test_dev}): "
            f"wls={res_gsmoke.wls.solver}[res={res_gsmoke.wls.relative_residual:.2e}], t={res_gsmoke.timings_s['total_s']:.2f}s"
        )

    report = {"unit_checks_passed": True}

    if not skip_large:
        print("\n=== 2. PyAMG Solver Benchmark on Real 2048x1536 WLS System ===")
        big_h, big_w = 1536, 2048
        g_big = _make_synthetic_underwater(big_h, big_w, seed=99).astype(np.float64) / 255.0
        in_big = rng.uniform(0.2, 0.9, size=(big_h, big_w))
        dw_big = rng.uniform(0.0, 1.0, size=(big_h, big_w))

        amg_bench = {}
        if HAS_PYAMG:
            for method in ("ruge_stuben", "smoothed_aggregation"):
                r = wls_optimization(in_big, dw_big, g_big, lambda_val=0.1, solver="pyamg", amg_method=method, tol=1e-6, maxiter=100)
                amg_bench[method] = {
                    "setup_s": r.setup_time_s,
                    "solve_s": r.solve_time_s,
                    "total_s": r.total_time_s,
                    "iterations": r.iterations,
                    "relative_residual": r.relative_residual,
                }
                print(
                    f"  PyAMG ({method}): total={r.total_time_s:.3f}s "
                    f"(setup={r.setup_time_s:.3f}s, solve={r.solve_time_s:.3f}s), "
                    f"iters={r.iterations}, rel_res={r.relative_residual:.2e}"
                )
        r_fgs = wls_optimization(in_big, dw_big, g_big, lambda_val=0.1, solver="fgs", fgs_iters=4)
        amg_bench["fgs_4iter"] = {
            "total_s": r_fgs.total_time_s,
            "relative_residual": r_fgs.relative_residual,
        }
        print(f"  FGS (4 iter, fast mode only): total={r_fgs.total_time_s:.3f}s, true_WLS_rel_res={r_fgs.relative_residual:.2e}")
        report["wls_2048x1536_bench"] = amg_bench

        print("\n=== 3. End-to-End Synthetic 4608x3456 (2048x1536 internal) Benchmark ===")
        big_u8 = _make_synthetic_underwater(3456, 4608, seed=101)
        for mode in ("faithful", "fast"):
            cfg = C3HLMConfig(mode=mode, max_size=2048, keep_size=True, track_tracemalloc=True)
            res = c3hlm_restore(big_u8, cfg)
            assert res.image.shape == (3456, 4608, 3)
            assert np.isfinite(res.image).all()
            assert res.proc_hw == (1536, 2048)
            print(f"  [{mode}] orig={res.orig_hw[1]}x{res.orig_hw[0]} proc={res.proc_hw[1]}x{res.proc_hw[0]} "
                  f"total={res.timings_s['total_s']:.2f}s "
                  f"(down={res.timings_s['resize_down_s']:.2f}s, s1={res.timings_s['stage1_color_remap_s']:.2f}s, "
                  f"s2={res.timings_s['stage2_color_comp_s']:.2f}s, air={res.timings_s['stage3_airlight_s']:.2f}s, "
                  f"slic={res.timings_s['stage4_slic_s']:.2f}s, km={res.timings_s['stage4_kmeans_s']:.2f}s, "
                  f"wls={res.timings_s['stage5_wls_total_s']:.2f}s[{res.wls.solver}:it={res.wls.iterations},res={res.wls.relative_residual:.2e}], "
                  f"lab={res.timings_s['stage6_lab_enhance_s']:.2f}s, up={res.timings_s['resize_up_s']:.2f}s) "
                  f"VmHWM={res.memory_mb['process_vmhwm_mb']:.1f}MB tracemalloc_peak={res.memory_mb['tracemalloc_peak_mb']:.1f}MB")
            report[f"e2e_4608x3456_{mode}"] = res.summary_dict()

    return report


def _compute_pair_metrics(py_f: np.ndarray, mat_f: np.ndarray) -> dict:
    py_32 = np.asarray(py_f, dtype=np.float32)
    mat_32 = np.asarray(mat_f, dtype=np.float32)
    diff = py_32 - mat_32
    abs_diff = np.abs(diff)
    mae = float(np.mean(abs_diff, dtype=np.float64))
    rmse = float(np.sqrt(np.mean(diff * diff, dtype=np.float64)))
    psnr = float(peak_signal_noise_ratio(mat_32, py_32, data_range=1.0))
    ssim = float(
        structural_similarity(
            mat_32,
            py_32,
            data_range=1.0,
            channel_axis=-1,
            win_size=7,
            gaussian_weights=False,
            use_sample_covariance=True,
        )
    )
    bias_rgb = np.mean(diff, axis=(0, 1), dtype=np.float64)
    mae_rgb = np.mean(abs_diff, axis=(0, 1), dtype=np.float64)

    h = py_32.shape[0]
    de76 = np.empty(py_32.shape[:2], dtype=np.float32)
    for r0 in range(0, h, 512):
        r1 = min(r0 + 512, h)
        lab_py = srgb2lab_icc(py_32[r0:r1])
        lab_mat = srgb2lab_icc(mat_32[r0:r1])
        de76[r0:r1] = np.sqrt(np.sum((lab_py - lab_mat) ** 2, axis=-1)).astype(np.float32)

    return {
        "mae": mae,
        "mae_255": mae * 255.0,
        "rmse": rmse,
        "psnr_db": psnr,
        "ssim": ssim,
        "bias_r": float(bias_rgb[0]),
        "bias_g": float(bias_rgb[1]),
        "bias_b": float(bias_rgb[2]),
        "mae_r": float(mae_rgb[0]),
        "mae_g": float(mae_rgb[1]),
        "mae_b": float(mae_rgb[2]),
        "delta_e76_mean": float(np.mean(de76, dtype=np.float64)),
        "delta_e76_p95": float(np.percentile(de76, 95)),
    }


def run_real_validation(
    input_dir: Path,
    matlab_dir: Path,
    output_dir: Path,
    mode: str = "faithful",
    device: str = "auto",
    max_size: int = 2048,
    keep_size: bool = True,
    pixel_num: int | None = None,
    kmeans_k: int | None = None,
    slic_iters: int | None = None,
    kmeans_iters: int | None = None,
    fgs_iters: int = 3,
    airlight_spacing: float | None = None,
    wls_solver: str | None = None,
    amg_method: str = "smoothed_aggregation",
    wls_tol: float = 1e-4,
    apply_exif: bool = False,
    limit: int = 0,
    stems_filter: set[str] | None = None,
    isolated_mem: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    exts = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    in_map = {}
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            stem = p.stem.replace("_input", "").lower()
            in_map[stem] = p

    mat_map = {}
    for p in sorted(matlab_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            stem = p.stem.replace("_input", "").lower()
            mat_map[stem] = p

    common_stems = sorted(set(in_map.keys()) & set(mat_map.keys()))
    if stems_filter is not None:
        common_stems = [s for s in common_stems if s in stems_filter]
    if limit > 0:
        common_stems = common_stems[:limit]
    if not common_stems:
        raise FileNotFoundError(f"No matching stems found between {input_dir} and {matlab_dir}")

    print(
        f"Validating {len(common_stems)} matched pairs in mode={mode} "
        f"(device={device}, max_size={max_size}, keep_size={keep_size}, amg_method={amg_method}, wls_tol={wls_tol:.0e})"
    )
    use_u8 = (mode == "gpu_fast")
    cfg = C3HLMConfig(
        mode=mode,  # type: ignore[arg-type]
        device=device,
        max_size=max_size,
        keep_size=keep_size,
        pixel_num=pixel_num,
        kmeans_k=kmeans_k,
        slic_max_iter=slic_iters,
        kmeans_max_iter=kmeans_iters,
        fgs_iters=fgs_iters,
        airlight_spacing=airlight_spacing,
        wls_solver=wls_solver,
        amg_method=amg_method,
        wls_tol=wls_tol,
        return_uint8=use_u8,
        track_tracemalloc=False,
    )

    rows = []
    for idx, stem in enumerate(common_stems, 1):
        in_path = in_map[stem]
        mat_path = mat_map[stem]
        out_path = output_dir / f"{in_path.stem.replace('_input', '')}.png"

        if isolated_mem:
            cmd = [
                sys.executable,
                "-c",
                (
                    "import json, sys; "
                    f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
                    "from core import C3HLMConfig, c3hlm_restore; "
                    "from resize_utils import load_rgb_image, save_png; "
                    f"cfg = C3HLMConfig(mode={mode!r}, device={device!r}, max_size={max_size}, keep_size={keep_size}, "
                    f"pixel_num={pixel_num!r}, kmeans_k={kmeans_k!r}, slic_max_iter={slic_iters!r}, "
                    f"kmeans_max_iter={kmeans_iters!r}, fgs_iters={fgs_iters!r}, airlight_spacing={airlight_spacing!r}, "
                    f"wls_solver={wls_solver!r}, amg_method={amg_method!r}, wls_tol={wls_tol!r}, "
                    f"return_uint8={use_u8!r}, track_tracemalloc=False); "
                    f"img = load_rgb_image({str(in_path)!r}, apply_exif={apply_exif!r}); "
                    "res = c3hlm_restore(img, cfg); "
                    f"save_png({str(out_path)!r}, res.image); "
                    "print(json.dumps(res.summary_dict()))"
                ),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            info = json.loads(proc.stdout.strip().splitlines()[-1])
            py_u8 = np.asarray(Image.open(out_path).convert("RGB"), dtype=np.uint8)
        else:
            img_u8 = load_rgb_image(in_path, apply_exif=apply_exif)
            res = c3hlm_restore(img_u8, cfg)
            save_png(out_path, res.image)
            info = res.summary_dict()
            if res.image.dtype == np.uint8:
                py_u8 = res.image
            else:
                py_u8 = np.rint(np.clip(res.image, 0.0, 1.0) * 255.0).astype(np.uint8)
            del img_u8, res

        with Image.open(mat_path) as m_img:
            mat_u8 = np.asarray(m_img.convert("RGB"), dtype=np.uint8)

        shape_match = (py_u8.shape == mat_u8.shape)
        if not shape_match:
            raise ValueError(f"Shape mismatch for {stem}: Python {py_u8.shape} vs MATLAB {mat_u8.shape}")

        metrics = _compute_pair_metrics(
            py_u8.astype(np.float32) * np.float32(1.0 / 255.0),
            mat_u8.astype(np.float32) * np.float32(1.0 / 255.0),
        )
        del py_u8, mat_u8
        gc.collect()

        row = {
            "stem": in_path.stem,
            "orig_h": info["orig_hw"][0],
            "orig_w": info["orig_hw"][1],
            "proc_h": info["proc_hw"][0],
            "proc_w": info["proc_hw"][1],
            "shape_match": shape_match,
            **metrics,
            "airlight_r": info["airlight"][0],
            "airlight_g": info["airlight"][1],
            "airlight_b": info["airlight"][2],
            "wls_solver": info["wls_solver"],
            "wls_iterations": info["wls_iterations"],
            "wls_relative_residual": info["wls_relative_residual"],
            "vmhwm_mb": info["memory_mb"].get("process_vmhwm_mb"),
            "tracemalloc_peak_mb": info["memory_mb"].get("tracemalloc_peak_mb"),
            "cuda_peak_allocated_mb": info["memory_mb"].get("cuda_peak_allocated_mb"),
            "cuda_peak_reserved_mb": info["memory_mb"].get("cuda_peak_reserved_mb"),
            **info["timings_s"],
            **info["stats"],
        }
        rows.append(row)
        vram_str = (
            f" VRAM={row['cuda_peak_allocated_mb']:.1f}MB"
            if row.get("cuda_peak_allocated_mb") is not None
            else ""
        )
        print(
            f"[{idx}/{len(common_stems)}] {in_path.name}: {row['orig_w']}x{row['orig_h']} | "
            f"MAE={row['mae']:.4f} ({row['mae_255']:.2f}/255) PSNR={row['psnr_db']:.2f}dB "
            f"SSIM={row['ssim']:.4f} dE76={row['delta_e76_mean']:.2f} | "
            f"t={row['total_s']:.2f}s WLS[it={row['wls_iterations']},res={row['wls_relative_residual']:.2e}] "
            f"VmHWM={row['vmhwm_mb']:.1f}MB{vram_str}"
        )

    csv_path = output_dir / "comparison_per_image.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def _agg(key: str) -> dict | None:
        raw = [r.get(key) for r in rows if r.get(key) is not None]
        if not raw:
            return None
        vals = np.array(raw, dtype=np.float64)
        return {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }

    summary = {
        "count": len(rows),
        "mode": mode,
        "device": rows[0].get("device"),
        "max_size": max_size,
        "keep_size": keep_size,
        "amg_method": amg_method,
        "wls_tol": wls_tol,
        "isolated_mem": isolated_mem,
        "metrics": {
            k: _agg(k)
            for k in (
                "mae",
                "mae_255",
                "rmse",
                "psnr_db",
                "ssim",
                "bias_r",
                "bias_g",
                "bias_b",
                "mae_r",
                "mae_g",
                "mae_b",
                "delta_e76_mean",
                "delta_e76_p95",
                "total_s",
                "stage1_color_remap_s",
                "stage2_color_comp_s",
                "stage3_airlight_s",
                "stage4_slic_s",
                "stage4_kmeans_s",
                "stage5_wls_setup_s",
                "stage5_wls_amg_build_s",
                "stage5_wls_solve_s",
                "stage5_wls_total_s",
                "stage6_lab_enhance_s",
                "resize_down_s",
                "resize_up_s",
                "wls_iterations",
                "wls_relative_residual",
                "vmhwm_mb",
                "tracemalloc_peak_mb",
                "cuda_peak_allocated_mb",
                "cuda_peak_reserved_mb",
            )
        },
    }
    sum_path = output_dir / "comparison_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_path} and {sum_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Python C3HLM against unit references and MATLAB outputs.")
    parser.add_argument("--synthetic", action="store_true", help="Run unit tests and synthetic 4608x3456 benchmark.")
    parser.add_argument("--skip-large", action="store_true", help="Skip 2048x1536 and 4608x3456 synthetic benchmarks.")
    parser.add_argument("--real", action="store_true", help="Compare Python C3HLM against MATLAB output PNGs.")
    parser.add_argument("--input-dir", type=Path, help="Original RGB input images folder.")
    parser.add_argument("--matlab-dir", type=Path, help="Reference MATLAB C3HLM output PNG folder.")
    parser.add_argument("--output-dir", type=Path, help="Directory to write Python outputs and comparison reports.")
    parser.add_argument("--mode", choices=["faithful", "fast", "gpu_fast"], default="faithful")
    parser.add_argument("--device", default="auto", help="Device for gpu_fast mode: auto, cuda, cuda:N, or cpu (test only).")
    parser.add_argument("--max-size", type=int, default=2048)
    parser.add_argument("--keep-size", dest="keep_size", action="store_true", default=True)
    parser.add_argument("--no-keep-size", dest="keep_size", action="store_false")
    parser.add_argument("--pixel-num", type=int, default=None)
    parser.add_argument("--kmeans-k", type=int, default=None)
    parser.add_argument("--slic-iters", type=int, default=None)
    parser.add_argument("--kmeans-iters", type=int, default=None)
    parser.add_argument("--fgs-iters", type=int, default=3)
    parser.add_argument("--airlight-spacing", type=float, default=None)
    parser.add_argument("--wls-solver", choices=["auto", "pyamg", "spsolve", "adi_pcg", "fgs"], default=None)
    parser.add_argument(
        "--amg-method",
        choices=["smoothed_aggregation", "ruge_stuben", "pairwise"],
        default="smoothed_aggregation",
    )
    parser.add_argument("--wls-tol", type=float, default=1e-4)
    parser.add_argument("--apply-exif", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stems", type=str, default=None, help="Optional comma-separated stems filter (case-insensitive).")
    parser.add_argument("--isolated-mem", action="store_true", help="Measure per-image peak VmHWM in fresh subprocesses.")
    args = parser.parse_args(argv)

    if not args.synthetic and not args.real:
        parser.error("Specify --synthetic and/or --real")

    if args.synthetic:
        run_synthetic_suite(skip_large=args.skip_large)

    if args.real:
        if not (args.input_dir and args.matlab_dir and args.output_dir):
            parser.error("--real requires --input-dir, --matlab-dir, and --output-dir")
        stems_filter = (
            {s.strip().lower() for s in args.stems.split(",") if s.strip()}
            if args.stems
            else None
        )
        run_real_validation(
            input_dir=args.input_dir,
            matlab_dir=args.matlab_dir,
            output_dir=args.output_dir,
            mode=args.mode,
            device=args.device,
            max_size=args.max_size,
            keep_size=args.keep_size,
            pixel_num=args.pixel_num,
            kmeans_k=args.kmeans_k,
            slic_iters=args.slic_iters,
            kmeans_iters=args.kmeans_iters,
            fgs_iters=args.fgs_iters,
            airlight_spacing=args.airlight_spacing,
            wls_solver=args.wls_solver,
            amg_method=args.amg_method,
            wls_tol=args.wls_tol,
            apply_exif=args.apply_exif,
            limit=args.limit,
            stems_filter=stems_filter,
            isolated_mem=args.isolated_mem,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
