# C3HLM Python (`c3hlm_py`) — CPU Faithful & Colab GPU Fast Implementation

Standalone Python port of **C3HLM** (*Constrained Color Compensation + Background Light Color Space-based Haze-Line Model*, Wang et al., IEEE TGRS 2024) with three execution modes:

| Mode | Target Device | WLS Solver | Default SLIC / K-Means | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **`gpu_fast`** | **CUDA GPU (Colab T4 / L4)** | **Matrix-free float64 PCR Min-FGS** (`3` sweeps) | `20,000` / `1,000` (`6` / `30` iters) | **Recommended for Google Colab GPU** |
| `faithful` | CPU | PyAMG `smoothed_aggregation` + CG (`tol=1e-4`) | `50,000` / `2,000` (`10` / `100` iters) | High-precision MATLAB-aligned CPU reference |
| `fast` | CPU | Matrix-free float64 Thomas Min-FGS (`3` sweeps) | Adaptive `<=10,000` / `500` | CPU fast approximation |

> **Important (No Silent Fallback):** `gpu_fast` runs end-to-end on PyTorch CUDA and **refuses to silently fall back** to slow CPU PyAMG if CUDA is unavailable or fails. It raises an explicit `RuntimeError` explaining how to switch runtimes or explicitly select `fast` / `faithful`.

---

## 1. File Structure

- `__init__.py`: Public package exports (`c3hlm_restore`, `CCCBLSHL`, `C3HLMConfig`, `c3hlm_restore_gpu`, etc.).
- `core.py`: `C3HLMConfig`, `C3HLMResult`, CPU `faithful` / `fast` pipeline (`2D cKDTree` K-Means++, `skimage` SLIC, stage/memory telemetry), and dispatcher.
- `gpu_ops.py`: Pure PyTorch CUDA tensor primitives — ICC D50 sRGB↔Lab, MATLAB `imadjust`, GPU 5-bit Wu histogramming + chunked cuBLAS 2D Hough voting, GPU 2D grid SLIC, tiled GPU 2D K-Means++, and **float64 Parallel Cyclic Reduction (PCR)** matrix-free Min-FGS WLS solver.
- `gpu_core.py`: End-to-end `gpu_fast` pipeline (`c3hlm_restore_gpu`) keeping data on GPU from uint8 upload through bicubic downscale, 6 restoration stages, and bicubic upscale, with `torch.cuda.max_memory_allocated` tracking.
- `wls.py`: CPU WLS assembly (`build_wls_system`), PyAMG solver, OOM guard (blocks direct `spsolve` above `200,000` unknowns unless forced), $O(N)$-memory `adi_pcg` fallback, and CPU Min-FGS.
- `airlight.py`: Deterministic Wu minimum-variance color quantization (`N=1000`) and chunked 2D Hough voting.
- `color_space.py`: ICC D50 Bradford-adapted `srgb2lab_icc` / `lab2srgb_icc`, MATLAB BT.601 `rgb2gray_matlab`, and 256-bin `imadjust_matlab`.
- `grayscale_remapping.py`: MATLAB Hazen quantile (`method='hazen'`) channel stretching.
- `resize_utils.py`: EXIF-configurable RGB loader (`apply_exif=False` to match MATLAB `imread`), MATLAB `imresize` ceiling sizing (`4608×3456` with `max_size=2048` → `2048×1536`), bicubic resampling, and PNG saving.
- `cli.py`: Recursive batch runner mirroring `c3hlm_main.m` (`_input` stripping, PNG output, `run_metrics.csv` / `run_summary.json` reporting).
- `validate.py`: Synthetic unit/equivalence test suite (`--synthetic`) and MATLAB-vs-Python real image validation script (`--real`).

---

## 2. Installation

### Google Colab (CUDA GPU pre-installed)
Colab already ships with CUDA-enabled `torch`, `numpy`, `scipy`, `scikit-image`, and `Pillow`. You only need `pyamg` if you also intend to run CPU `faithful` mode:

```bash
pip install -q -r /content/drive/MyDrive/ECE253_Project/code/c3hlm_py/requirements_c3hlm.txt
```

### Local / Custom Environment
```bash
pip install -r requirements_c3hlm.txt
# Plus CUDA-enabled PyTorch matching your CUDA toolkit, e.g.:
# pip install torch --index-url https://download.pytorch.org/whl/cu124
```

---

## 3. Google Colab Quick-Start Commands (Copy & Paste)

### Cell 1: Mount Drive, Check GPU & Install Dependencies
```python
from google.colab import drive
drive.mount("/content/drive")

import sys, torch
sys.path.insert(0, "/content/drive/MyDrive/ECE253_Project/code")

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
```

```bash
pip install -q -r /content/drive/MyDrive/ECE253_Project/code/c3hlm_py/requirements_c3hlm.txt
```

### Cell 2: Single-Image Python API Test (`4608×3456` → `2048×1536` → `4608×3456`)
```python
import sys
sys.path.insert(0, "/content/drive/MyDrive/ECE253_Project/code")

from c3hlm_py import C3HLMConfig, c3hlm_restore, load_rgb_image, save_png

in_path = "/content/drive/MyDrive/ECE253_Project/datasets/our_dataset_2/MICR0001.JPG"
out_path = "/content/MICR0001_gpu_fast.png"

img = load_rgb_image(in_path)
cfg = C3HLMConfig(
    mode="gpu_fast",
    device="cuda",
    max_size=2048,
    keep_size=True,
    pixel_num=20000,    # 可调：例如 20000 或 30000
    kmeans_k=1000,      # 可调：例如 1000 或 1500
    slic_max_iter=6,
    fgs_iters=3,
    return_uint8=True,
)
res = c3hlm_restore(img, cfg)
save_png(out_path, res.image)

print("Orig -> Proc -> Out:", res.orig_hw, "->", res.proc_hw, "->", res.image.shape)
print("Airlight:", res.airlight)
print("WLS:", res.wls.solver, "rel_res:", f"{res.wls.relative_residual:.3e}")
print("Timings (s):", {k: round(v, 3) for k, v in res.timings_s.items()})
print("Peak VRAM (MB):", res.memory_mb.get("cuda_peak_allocated_mb"), "Reserved (MB):", res.memory_mb.get("cuda_peak_reserved_mb"))
```

### Cell 3: Batch CLI Processing on Colab GPU (`gpu_fast`)
```bash
python3 /content/drive/MyDrive/ECE253_Project/code/c3hlm_py/cli.py \
  --input-dir /content/drive/MyDrive/ECE253_Project/datasets/our_dataset_2 \
  --output-dir /content/c3hlm_gpu_fast_out \
  --mode gpu_fast \
  --device cuda \
  --max-size 2048 \
  --keep-size \
  --pixel-num 20000 \
  --kmeans-k 1000 \
  --slic-iters 6 \
  --fgs-iters 3 \
  --save-report
```

### Cell 4: MATLAB vs Python Consistency Validation on Colab (`validate.py --real`)
```bash
# 1. 运行内置单元测试（验证 PCR、Min-FGS、Lab、Airlight 与无回退保护）
python3 -u /content/drive/MyDrive/ECE253_Project/code/c3hlm_py/validate.py --synthetic --skip-large

# 2. 对比 gpu_fast 输出与 MATLAB Cameron_EnhancedDataset/C3HLM 参考输出
python3 -u /content/drive/MyDrive/ECE253_Project/code/c3hlm_py/validate.py --real \
  --input-dir /content/drive/MyDrive/ECE253_Project/datasets/our_dataset_2 \
  --matlab-dir /content/drive/MyDrive/ECE253_Project/Cameron_EnhancedDataset/C3HLM \
  --output-dir /content/c3hlm_val_gpu_fast \
  --mode gpu_fast \
  --device cuda \
  --max-size 2048 \
  --keep-size
```

---

## 4. Architecture Highlights (`gpu_fast` Mode)

1. **Minimal Host↔Device Transfer**: Uploads uint8 `(H, W, 3)` (~47.8 MB for `4608×3456`) once to GPU, performs bicubic downscaling/upscaling on GPU via `F.interpolate`, and when `return_uint8=True` transfers only the final uint8 RGB image back to CPU.
2. **Matrix-Free Float64 PCR Min-FGS WLS**: Instead of constructing a `3.15M × 3.15M` sparse CSR matrix or calling PyAMG on CPU, WLS uses Min et al. (TIP 2014) alternating 1D WLS sweeps solved by **Parallel Cyclic Reduction (PCR)** in `torch.float64` ($\lceil \log_2 N \rceil = 11$ vectorized steps at `W=2048`, zero Python row/column loops, preserving exact MATLAB gradient affinities and top-row boundary conditions). Exact matrix-free relative residual `||A u - b|| / ||b||` is computed and logged on GPU.
3. **Pure-PyTorch GPU SLIC & Tiled K-Means++**: Computes SLIC directly on GPU over 9 local neighbor cells per pixel (`pixel_num=20000, slic_max_iter=6` default, configurable) and runs tiled GPU K-Means++ (`kmeans_k=1000, tile_size=4096`) to keep peak VRAM well within Tesla T4's 16 GB limit.
4. **GPU Airlight Estimation**: Builds the 5-bit `32×32×32` color statistics on GPU via 5 `torch.bincount` calls, transfers only ~1.3 MB to CPU for deterministic Wu box splitting, then runs chunked cuBLAS 2D Hough voting on GPU.

---

## 5. Audit of Original MATLAB Files (Preserved Unchanged)

- **`CCCBLSHL.m` line 1 (`CCCBLSHZ`) vs `c3hlm_main.m` line 74 (`CCCBLSHL`)**: `CCCBLSHL.m` defines `function [img_Restored] = CCCBLSHZ(Input,~)`, whereas `c3hlm_main.m` invokes `CCCBLSHL(Input)`. In MATLAB, the `.m` filename on disk overrides the internal function header name (only triggering an `FNM` editor warning), so execution works under MATLAB; in Python we preserve `CCCBLSHL` as the public alias.
- **`estimate_airlight.m` line 25**: Checks `~exist('n_colors','var')` instead of `'N'`, causing custom `N` arguments to be overwritten with `1000`.
- **Dead variables / redundant work in originals**: `Mean` in `Grayscale_remapping.m` (L13–15) and `A_ra` in `CCCBLSHL.m` (L203) are unused; `CCCBLSHL.m` lines 29–41 discard two channels of `Grayscale_remapping` immediately after computing all three.

---

## 6. Local Verification Status (Measured vs Pending on Colab GPU)

- **Locally Verified (`python3 -m py_compile` & `validate.py --synthetic --skip-large` on 2-core Xeon CPU + `torch 2.15.0+cpu`)**:
  - WLS C-order vs MATLAB F-order reference (`48×64`): `max_abs_diff = 3.099e-13`
  - WLS PyAMG `smoothed_aggregation` vs `spsolve` (`384×512`): `max_abs_diff = 1.27e-08`, `rel_res = 9.32e-07`
  - WLS OOM guard: blocks `spsolve` above `200,000` unknowns (`500×500`)
  - PCR `float64` tridiagonal solver vs NumPy Thomas (`N=257` & `N=512`): `max_abs_diff <= 1.957e-13`
  - `min_fgs_wls_gpu` vs CPU Min-FGS (`256×256`): `max_abs_diff = 4.685e-14`, `res_diff = 9.308e-13`
  - Torch ICC D50 Lab round-trip & `imadjust` vs NumPy: `8.337e-15` and `0.000e+00`
  - `estimate_airlight_gpu` vs CPU `estimate_airlight`: `max_abs_diff = 0.000e+00`
  - `vote_2d_chunked` vs triple-loop MATLAB translation: `max_abs_diff = 8.882e-16`
  - Vectorized Stage 1 vs loop + `sortrows`: `max_abs_diff = 0.000e+00`
  - `gpu_fast` no-silent-fallback check: confirmed `RuntimeError` when CUDA is unavailable
  - `gpu_fast` end-to-end smoke (`128×96` on CPU torch): passed
- **Single real-image CPU `faithful` measurement (`MICR0001.JPG`, `4608×3456` → `2048×1536` → `4608×3456`, prior to GPU pivot)**:
  - `PSNR = 30.11 dB`, `SSIM = 0.9763`, `MAE = 0.0225 (5.73/255)`, `dE76 = 2.78`, `total = 87.97 s` (`WLS = 64.65 s` on 2-core CPU), `VmHWM = 2694.1 MB`.
- **Pending Colab Verification**: Because this VM has no CUDA GPU, actual `gpu_fast` runtime per `4608×3456` image, peak CUDA VRAM, and full-dataset `PSNR`/`SSIM`/detection performance are **not claimed as measured** and should be benchmarked directly in your Colab T4/L4 runtime using the commands in Section 3.
