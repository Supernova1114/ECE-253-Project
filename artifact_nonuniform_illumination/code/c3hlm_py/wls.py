"""Weighted Least Squares (WLS) optimization solver with PyAMG acceleration and no-OOM guarantees."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from .color_space import rgb2gray_matlab
except ImportError:
    from color_space import rgb2gray_matlab

try:
    import pyamg  # type: ignore

    HAS_PYAMG = True
except ImportError:
    pyamg = None
    HAS_PYAMG = False


@dataclass
class WLSResult:
    output: np.ndarray
    solver: str
    iterations: int
    relative_residual: float
    setup_time_s: float
    solve_time_s: float
    total_time_s: float
    num_unknowns: int
    nnz: int
    converged: bool
    amg_build_time_s: float = 0.0


def _solve_tridiag_batch(
    a_sub: np.ndarray,
    b_diag: np.ndarray,
    c_sup: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Vectorized batch Thomas solver along the last axis.

    Parameters
    ----------
    a_sub : (M, N-1) lower off-diagonal (a_sub[:, j] couples j and j+1)
    b_diag : (M, N) main diagonal
    c_sup : (M, N-1) upper off-diagonal (c_sup[:, j] couples j and j+1)
    rhs : (M, N) right-hand side
    """
    m, n = rhs.shape
    if n == 1:
        return rhs / b_diag

    c_prime = np.empty((m, n - 1), dtype=np.float64)
    d_prime = np.empty((m, n), dtype=np.float64)

    inv_b0 = 1.0 / b_diag[:, 0]
    c_prime[:, 0] = c_sup[:, 0] * inv_b0
    d_prime[:, 0] = rhs[:, 0] * inv_b0

    for j in range(1, n - 1):
        denom = 1.0 / (b_diag[:, j] - a_sub[:, j - 1] * c_prime[:, j - 1])
        c_prime[:, j] = c_sup[:, j] * denom
        d_prime[:, j] = (rhs[:, j] - a_sub[:, j - 1] * d_prime[:, j - 1]) * denom

    denom_last = 1.0 / (b_diag[:, n - 1] - a_sub[:, n - 2] * c_prime[:, n - 2])
    d_prime[:, n - 1] = (rhs[:, n - 1] - a_sub[:, n - 2] * d_prime[:, n - 2]) * denom_last

    x = np.empty((m, n), dtype=np.float64)
    x[:, n - 1] = d_prime[:, n - 1]
    for j in range(n - 2, -1, -1):
        x[:, j] = d_prime[:, j] - c_prime[:, j] * x[:, j + 1]
    return x


def _prepare_wls_arrays(
    in_map: np.ndarray,
    data_weight: np.ndarray,
    guidance: np.ndarray,
    lambda_val: float = 0.05,
    small_num: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact normalized data weights, boundary condition, and directional smoothness weights."""
    in_work = np.asarray(in_map, dtype=np.float64).copy()
    dw = np.asarray(data_weight, dtype=np.float64).copy()
    g_gray = rgb2gray_matlab(guidance)

    if in_work.shape != dw.shape or in_work.shape != g_gray.shape:
        raise ValueError(
            f"Shape mismatch: in={in_work.shape}, data_weight={dw.shape}, guidance={g_gray.shape}"
        )

    h, w = g_gray.shape

    # Smoothness weights along vertical (dy) and horizontal (dx) directions
    dy_diff = np.diff(g_gray, axis=0)
    dy = np.zeros((h, w), dtype=np.float64)
    if h > 1:
        dy[:-1, :] = -lambda_val / (dy_diff * dy_diff + small_num)

    dx_diff = np.diff(g_gray, axis=1)
    dx = np.zeros((h, w), dtype=np.float64)
    if w > 1:
        dx[:, :-1] = -lambda_val / (dx_diff * dx_diff + small_num)

    # Normalize data_weight exactly as wls_optimization.m lines 59-60
    dw -= float(dw.min())
    dw /= float(dw.max()) + small_num

    # Top-row boundary condition (wls_optimization.m lines 65-68)
    reliability_mask = dw[0, :] < 0.6
    if np.any(reliability_mask):
        in_row1 = np.min(in_work, axis=0)
        dw[0, reliability_mask] = 0.8
        in_work[0, reliability_mask] = in_row1[reliability_mask]

    return in_work, dw, dx, dy


def build_wls_system(
    in_map: np.ndarray,
    data_weight: np.ndarray,
    guidance: np.ndarray,
    lambda_val: float = 0.05,
    small_num: float = 1e-5,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble the 5-point inhomogeneous Laplacian WLS linear system A x = b directly in sorted CSR order."""
    in_work, dw, dx, dy = _prepare_wls_arrays(
        in_map, data_weight, guidance, lambda_val=lambda_val, small_num=small_num
    )
    h, w = in_work.shape
    k = h * w

    ea = dx.ravel()
    we = np.empty(k, dtype=np.float64)
    we[0] = 0.0
    if k > 1:
        we[1:] = ea[:-1]
    so = dy.ravel()
    no = np.empty(k, dtype=np.float64)
    no[:w] = 0.0
    if k > w:
        no[w:] = so[:-w]

    dw_flat = dw.ravel()
    diag = dw_flat - (ea + we + so + no)

    idx_dtype = np.int32 if k < (1 << 31) else np.int64
    rows = np.arange(k, dtype=idx_dtype)
    cols_mat = np.empty((k, 5), dtype=idx_dtype)
    vals_mat = np.empty((k, 5), dtype=np.float64)

    # Column order per row: (i - w, i - 1, i, i + 1, i + w) -> strictly ascending!
    cols_mat[:, 0] = rows - w
    vals_mat[:, 0] = no
    cols_mat[:, 1] = rows - 1
    vals_mat[:, 1] = we
    cols_mat[:, 2] = rows
    vals_mat[:, 2] = diag
    cols_mat[:, 3] = rows + 1
    vals_mat[:, 3] = ea
    cols_mat[:, 4] = rows + w
    vals_mat[:, 4] = so

    mask = np.ones((k, 5), dtype=bool)
    mask[:w, 0] = False
    mask[0::w, 1] = False
    mask[w - 1 :: w, 3] = False
    mask[k - w :, 4] = False

    indptr = np.empty(k + 1, dtype=idx_dtype)
    indptr[0] = 0
    np.cumsum(mask.sum(axis=1), out=indptr[1:])
    m_flat = mask.ravel()

    A = sp.csr_matrix((vals_mat.ravel()[m_flat], cols_mat.ravel()[m_flat], indptr), shape=(k, k))
    A.has_sorted_indices = True
    b = dw_flat * in_work.ravel()
    return A, b, in_work, dw, dx, dy


def _solve_fgs_core(
    in_work: np.ndarray,
    dw: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    n_iters: int = 3,
) -> np.ndarray:
    """Min et al. (TIP 2014) Fast Global Smoother: unconditionally stable alternating 1D WLS sweeps."""
    h, w = in_work.shape
    u = in_work.copy()

    if w > 1:
        dx_in = dx[:, :-1]
        west = np.zeros((h, w), dtype=np.float64)
        west[:, 1:] = dx_in
        dx_sum = dx + west
    else:
        dx_in = np.empty((h, 0), dtype=np.float64)
        dx_sum = np.zeros((h, w), dtype=np.float64)

    if h > 1:
        dy_in = dy[:-1, :]
        north = np.zeros((h, w), dtype=np.float64)
        north[1:, :] = dy_in
        dy_sum_t = (dy + north).T
        dy_in_t = dy_in.T
    else:
        dy_in_t = np.empty((w, 0), dtype=np.float64)
        dy_sum_t = np.zeros((w, h), dtype=np.float64)

    dw_t = dw.T
    denom_scale = float(4.0 ** n_iters - 1.0)
    for it in range(n_iters):
        sc = 1.5 * float(4.0 ** (n_iters - 1 - it)) / max(denom_scale, 1.0)
        if w > 1:
            diag_x = np.maximum(dw - sc * dx_sum, 1e-15)
            off_x = sc * dx_in
            u = _solve_tridiag_batch(off_x, diag_x, off_x, dw * u)
        if h > 1:
            diag_y = np.maximum(dw_t - sc * dy_sum_t, 1e-15)
            off_y = sc * dy_in_t
            u = _solve_tridiag_batch(off_y, diag_y, off_y, dw_t * u.T).T

    return u


def wls_relative_residual_matrix_free(
    u: np.ndarray,
    in_work: np.ndarray,
    dw: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> float:
    """Compute exact ||A u - b||_2 / ||b||_2 without allocating sparse matrix A."""
    h, w = u.shape
    Au = dw * u
    if h > 1:
        vd = -dy[:-1, :] * (u[:-1, :] - u[1:, :])
        Au[:-1, :] += vd
        Au[1:, :] -= vd
    if w > 1:
        hd = -dx[:, :-1] * (u[:, :-1] - u[:, 1:])
        Au[:, :-1] += hd
        Au[:, 1:] -= hd
    b = dw * in_work
    b_norm = float(np.linalg.norm(b))
    res_norm = float(np.linalg.norm(Au - b))
    return res_norm / max(b_norm, 1e-12)


def _make_adi_spd_preconditioner(
    A: sp.csr_matrix,
    dw: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
) -> spla.LinearOperator:
    """Symmetric X-Y-X line-ADI SPD preconditioner (O(N) memory, safe fallback if pyamg is absent)."""
    h, w = dw.shape
    k = h * w

    if w > 1:
        dx_inner = dx[:, :-1]
        west = np.zeros((h, w), dtype=np.float64)
        west[:, 1:] = dx_inner
    else:
        dx_inner = np.empty((h, 0), dtype=np.float64)
        west = np.zeros((h, w), dtype=np.float64)

    if h > 1:
        dy_inner = dy[:-1, :]
        north = np.zeros((h, w), dtype=np.float64)
        north[1:, :] = dy_inner
        dy_inner_t = dy_inner.T
    else:
        dy_inner_t = np.empty((w, 0), dtype=np.float64)
        north = np.zeros((h, w), dtype=np.float64)

    # Full diagonal of A so both M_x = diag(A) + L_x_off and M_y = diag(A) + L_y_off satisfy 2M - A >= 0
    diag_full = dw - (dx + west + dy + north)
    diag_y_t = diag_full.T

    def _solve_x(rhs_2d: np.ndarray) -> np.ndarray:
        if w <= 1:
            return rhs_2d / diag_full
        return _solve_tridiag_batch(dx_inner, diag_full, dx_inner, rhs_2d)

    def _solve_y(rhs_2d: np.ndarray) -> np.ndarray:
        if h <= 1:
            return rhs_2d / diag_full
        return _solve_tridiag_batch(dy_inner_t, diag_y_t, dy_inner_t, rhs_2d.T).T

    def _apply(r_vec: np.ndarray) -> np.ndarray:
        r2d = r_vec.reshape(h, w)
        u = _solve_x(r2d)
        res1 = (r_vec - A @ u.ravel()).reshape(h, w)
        u = u + _solve_y(res1)
        res2 = (r_vec - A @ u.ravel()).reshape(h, w)
        u = u + _solve_x(res2)
        return u.ravel()

    return spla.LinearOperator((k, k), matvec=_apply, dtype=np.float64)


def wls_optimization(
    in_map: np.ndarray,
    data_weight: np.ndarray,
    guidance: np.ndarray,
    lambda_val: float = 0.05,
    solver: str = "auto",
    tol: float = 1e-4,
    maxiter: int = 100,
    direct_max_pixels: int = 200_000,
    allow_large_direct: bool = False,
    amg_method: str = "smoothed_aggregation",
    fgs_iters: int = 3,
) -> WLSResult:
    """Solve the WLS edge-preserving smoothing linear system with residual & iteration telemetry.

    Solvers:
      - 'auto': uses PyAMG if installed; otherwise uses 'spsolve' when num_unknowns <= direct_max_pixels,
                or O(N)-memory 'adi_pcg' above that threshold (strictly preventing OOM).
      - 'pyamg': Algebraic Multigrid + CG (recommended for megapixel images).
      - 'spsolve': Exact sparse direct solve (refuses > direct_max_pixels unless allow_large_direct=True).
      - 'adi_pcg': O(N)-memory symmetric line-ADI preconditioned CG (no extra packages needed).
      - 'fgs': Fast Global Smoother approximation (intended strictly for `fast` mode).
    """
    t_total_start = time.perf_counter()
    chosen = solver.lower()
    if chosen == "fgs":
        t_setup_start = t_total_start
        in_work, dw, dx, dy = _prepare_wls_arrays(
            in_map, data_weight, guidance, lambda_val=lambda_val
        )
        h, w = in_work.shape
        k = h * w
        t_setup = time.perf_counter() - t_setup_start

        t_solve_start = time.perf_counter()
        u_2d = _solve_fgs_core(in_work, dw, dx, dy, n_iters=fgs_iters)
        t_solve = time.perf_counter() - t_solve_start

        rel_residual = wls_relative_residual_matrix_free(u_2d, in_work, dw, dx, dy)
        nnz_est = 5 * k - 2 * (h + w)
        t_total = time.perf_counter() - t_total_start
        return WLSResult(
            output=u_2d,
            solver=f"fgs_{fgs_iters}iter",
            iterations=fgs_iters,
            relative_residual=rel_residual,
            setup_time_s=t_setup,
            solve_time_s=t_solve,
            total_time_s=t_total,
            num_unknowns=k,
            nnz=nnz_est,
            converged=True,
            amg_build_time_s=0.0,
        )

    t_setup_start = t_total_start
    A, b, in_work, dw, dx, dy = build_wls_system(
        in_map, data_weight, guidance, lambda_val=lambda_val
    )
    h, w = in_work.shape
    k = h * w
    t_setup = time.perf_counter() - t_setup_start

    if chosen == "auto":
        if HAS_PYAMG:
            chosen = "pyamg"
        elif k <= direct_max_pixels:
            chosen = "spsolve"
        else:
            warnings.warn(
                f"PyAMG is not installed and image has {k:,} pixels (> {direct_max_pixels:,}); "
                "using O(N)-memory 'adi_pcg' instead of 'spsolve' to avoid OOM. "
                "Install pyamg for much faster exact solves: pip install pyamg",
                RuntimeWarning,
                stacklevel=2,
            )
            chosen = "adi_pcg"

    if chosen == "spsolve" and k > direct_max_pixels and not allow_large_direct:
        raise MemoryError(
            f"Refusing direct sparse solve ('spsolve') for {k:,} unknowns "
            f"(> direct_max_pixels={direct_max_pixels:,}) to prevent OOM. "
            "Use solver='pyamg' or solver='adi_pcg'."
        )

    b_norm = float(np.linalg.norm(b))
    x0 = in_work.ravel().copy()
    t_amg_build = 0.0
    iterations = 0
    converged = True

    if chosen == "pyamg":
        if not HAS_PYAMG:
            raise ImportError("PyAMG requested but not installed. Run: pip install pyamg")
        t_amg_0 = time.perf_counter()
        if amg_method == "smoothed_aggregation":
            ml = pyamg.smoothed_aggregation_solver(A, strength="symmetric", max_coarse=500)
        elif amg_method == "ruge_stuben":
            ml = pyamg.ruge_stuben_solver(A)
        elif amg_method == "pairwise":
            ml = pyamg.aggregation.pairwise_solver(
                A, aggregate=("pairwise", {"theta": 0.25, "norm": "min", "matchings": 2}), max_coarse=500
            )
        else:
            raise ValueError(f"Unknown amg_method: {amg_method}")
        t_amg_build = time.perf_counter() - t_amg_0

        t_solve_start = time.perf_counter()
        residuals: list[float] = []
        x = ml.solve(b, x0=x0, tol=tol, maxiter=maxiter, accel="cg", residuals=residuals)
        t_solve = time.perf_counter() - t_solve_start
        # residuals includes initial residual at index 0
        iterations = max(0, len(residuals) - 1)
        chosen_label = f"pyamg_{amg_method}_cg"

    elif chosen == "spsolve":
        t_solve_start = time.perf_counter()
        x = spla.spsolve(A.tocsc(), b, permc_spec="MMD_AT_PLUS_A")
        t_solve = time.perf_counter() - t_solve_start
        iterations = 1
        chosen_label = "spsolve_mmd"

    elif chosen == "adi_pcg":
        t_solve_start = time.perf_counter()
        M = _make_adi_spd_preconditioner(A, dw, dx, dy)
        iters = [0]

        def _cb(_xk: np.ndarray) -> None:
            iters[0] += 1

        x, info = spla.cg(A, b, x0=x0, rtol=tol, atol=0.0, maxiter=maxiter, M=M, callback=_cb)
        t_solve = time.perf_counter() - t_solve_start
        iterations = iters[0]
        converged = (info == 0)
        chosen_label = "adi_pcg"

    else:
        raise ValueError(f"Unsupported WLS solver: {solver!r}")

    res_norm = float(np.linalg.norm(A @ x - b))
    rel_residual = res_norm / max(b_norm, 1e-12)
    if chosen in ("pyamg", "adi_pcg") and rel_residual > max(tol * 10.0, 1e-4):
        converged = False

    t_total = time.perf_counter() - t_total_start
    return WLSResult(
        output=x.reshape(h, w),
        solver=chosen_label,
        iterations=iterations,
        relative_residual=rel_residual,
        setup_time_s=t_setup,
        solve_time_s=t_solve,
        total_time_s=t_total,
        num_unknowns=k,
        nnz=int(A.nnz),
        converged=converged,
        amg_build_time_s=t_amg_build,
    )
