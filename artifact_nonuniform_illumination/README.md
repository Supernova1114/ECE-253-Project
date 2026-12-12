# ECE 253 — Underwater Non-Uniform Illumination Enhancement, Algorithmic Acceleration, and Downstream Bottle Detection

This directory contains the reproducible codebase, configurations, core trained weights, training logs, consolidated experimental summaries, and Colab notebooks for the **Non-Uniform Illumination**, **Algorithmic Acceleration**, **C3HLM Python/GPU Port**, and **Downstream Object Detection & Multi-Stage Pipeline Evaluation** components of the UCSD ECE 253 underwater image enhancement project.

---

## 1. Project Overview & Scope of Our Contributions

Underwater imagery suffers from three coupled degradations: **color distortion**, **backscattering / haze**, and **non-uniform illumination**. Beyond perceptual restoration metrics (PSNR / SSIM), we evaluate whether enhancement improves downstream underwater **bottle detection**.

### Contributions Contained in This Module

1. **Classical & Accelerated Retinex Enhancement**:
   - Documented single-scale/multi-scale Retinex (`MSR`) and locally weighted **Adaptive MSR** baselines ([`code/baselines.py`](code/baselines.py)).
   - **Fast Adaptive MSR** ([`code/fast_adaptive_msr.py`](code/fast_adaptive_msr.py)):
     - *Fast Pyramid* (multi-resolution Gaussian pyramid replacing huge spatial convolutions) yielding **36.45×** purely algorithmic speedup on CPU (`190.70 s` → `5.23 s` on `4608×3456`) and up to **163.92×** combined speedup on Tesla T4 GPU (`1.16 s` cold / `0.348 s` steady-state), with `99.20%` mean 8-bit pixel parity (`PSNR = 70.20 dB`, worst error ≤ 1 level across 26 images).
     - *Fast FFT* (reflective boundary padding + `torch.fft.rfft2`) achieving **99.994%** mean exact 8-bit pixel parity (`PSNR = 90.63 dB` vs 8-bit PNG ref; `130.61 dB` vs float32 ref) at `0.493 s/img` steady-state on T4.
2. **Zero-Reference Deep Curve Estimation (Zero-DCE) & Underwater Modifications**:
   - Clean PyTorch re-implementation matching official `enhance_net_nopool` (`79,416` parameters, [`code/model.py`](code/model.py)) trained strictly from scratch on NUIPUI without external weights.
   - Controlled ablations across **Phase 1 (`exp_A`–`exp_D`)** and **Phase 2 (`exp_E`–`exp_J2`)**, resolving color-loss runaway divergence and identifying **Phase 2 H1** (`exposure_target=0.4`, `ChromaticityPreservationLoss`, trained 60 epochs, best Epoch 56) which reaches **`19.16 dB` PSNR / `0.8336` SSIM** on NUIPUI test (+`2.93 dB` over Original Scratch, +`1.17 dB` over Official `Epoch99.pth`).
3. **Standalone Python / CUDA Port of C3HLM** ([`code/c3hlm_py/`](code/c3hlm_py/README_c3hlm.md)):
   - Faithful CPU reference (`PyAMG` WLS solver) plus end-to-end CUDA **`gpu_fast`** implementation (Wu color quantization, chunked 2D Hough voting, GPU SLIC/K-Means++, float64 Parallel Cyclic Reduction Min-FGS solver) processing `4608×3456` images in `2.50 s` (`PSNR = 31.46 dB`, `SSIM = 0.9732` vs MATLAB reference).
4. **Downstream Bottle Detection & Multi-Stage Evaluation**:
   - Standardized evaluation across **26 native `4608×3456` underwater bottle images** using both **v1 (87 bottles)** and updated **v2 (92 bottles)** ground-truth annotations (`COCO` `AP50` / `AP50-95` + fixed `conf=0.25, IoU=0.50` Precision/Recall/F1/Mean IoU).
   - Systematic comparison of **YOLO11m**, **YOLO11x** (`640`/`1280`, `rect=False` vs `rect=True`, `Tiled-1536`), **MBARI YOLOv8x**, and **25 RF-DETR Large pipelines** (single-stage, teammate methods, two-stage, and three-stage enhancement).

### External Teammate Components (Not Bundled Here)

Source code and model weights for teammate methods targeting color distortion and haze — **Ancuti**, **UIEC²-Net**, and **USUIR** — are maintained externally by teammates and are **not** included in this directory (see Section 14). Our downstream evaluation consumes their pre-generated enhanced image sets, while **C3HLM** is provided in full via [`code/c3hlm_py/`](code/c3hlm_py/README_c3hlm.md).

---

## 2. Repository Structure

```text
GitHub_Ready/
├── README.md                          # Unified module documentation (this file)
├── requirements_detection.txt         # Pinned downstream detector & COCOeval deps
├── .gitignore                         # Excludes datasets, >50MB weights, enhanced PNGs, caches
├── code/
│   ├── model.py, losses.py            # DCE-Net (79,416 params) & Phase 1/2 zero-ref losses
│   ├── train.py, evaluate.py          # Training/resume CLI & NUIPUI test evaluator
│   ├── inference.py, dataset.py       # Independent inference & fixed split validation
│   ├── utils.py, baselines.py         # Checkpoints, metrics, Original CPU MSR & Adaptive MSR
│   ├── fast_adaptive_msr.py           # Fast Pyramid & Fast FFT Adaptive MSR (CPU / CUDA)
│   ├── postprocess_adaptive_msr.py    # Batch 4K Fast Adaptive MSR CLI
│   ├── compare_methods.py             # Unified evaluator (supports Phase 1 D & Phase 2 H1)
│   ├── diagnostics.py                 # Validation brightness & cross-split duplicate audit
│   ├── visualize.py, self_test.py     # Figure plotting & CPU unit/integration tests
│   ├── test_fast_adaptive_msr.py      # Numerical parity tests for Pyramid & FFT vs CPU
│   ├── config.yaml                    # Default Original Zero-DCE Scratch & Retinex config
│   ├── configs/exp_{A..J2}.yaml       # Phase 1 (A-D) & Phase 2 (E-J2) ablation configs
│   ├── c3hlm_py/                      # Standalone C3HLM CPU + CUDA gpu_fast package (13 files)
│   ├── requirements.txt               # Core enhancement & analysis Python dependencies
│   ├── README.md                      # Zero-DCE core training & evaluation manual
│   ├── README_comparison.md           # Unified comparison script manual
│   ├── PHASE2_README.md               # Phase 2 chromaticity & exposure loss design manual
│   └── VALIDATION.md                  # Local CPU unit/integration validation record
├── notebooks/
│   ├── 01_ZeroDCE_Training_and_Evaluation.ipynb
│   ├── 02_Bottle_Detection_Evaluation.ipynb
│   ├── 03_Joint_Enhancement_and_Detection.ipynb
│   └── 04_Team_Combined_Pipeline.ipynb
├── checkpoints/
│   ├── zero_dce_scratch_seed42_l4/best.pth  # Original Scratch (200 ep budget, best Epoch 1)
│   ├── exp_D/best.pth                       # Phase 1 Modified Zero-DCE (60 ep, best Epoch 60)
│   └── exp_H1/best.pth                      # Phase 2 Modified Zero-DCE (60 ep, best Epoch 56)
├── splits/                            # Fixed NUIPUI splits (960 train / 120 val / 120 test)
├── datasets/
│   ├── annotations/                   # Legacy v1 YOLO TXT GT (26 imgs, 87 bottles; kept for NB 02–04 v1 runs)
│   └── annotations_v2/                # Authoritative v2 COCO JSON & YOLO TXT GT (26 imgs, 92 bottles)
├── logs/                              # Exact config.yaml, history.csv, environment.json (14 runs)
├── results/
│   ├── summary/                       # Consolidated CSV tables (01..07 + per-img & C3HLM)
│   ├── bottle_native_final/           # Native 4K inference timing CSV & manifest
│   ├── bottle_*_rfdetr_v*/            # 25 RF-DETR Large prediction JSONs, v1 GT/CSVs & v2 evaluation tables
│   ├── final_comparison_*/            # NUIPUI overall, per-category, & ablation CSVs
│   └── fast_adaptive_msr_validation/  # C3HLM->Adaptive MSR 26-image CPU timing logs
└── figures/                           # Lightweight PNG/SVG/JPG visualizations (each < 1.35 MB)
```

---

## 3. Environment Setup

Dependencies are intentionally separated so core Zero-DCE / Retinex users do not need heavy detection frameworks.

```bash
# 1. Core enhancement & analysis environment (Zero-DCE, Fast Adaptive MSR, plots)
pip install -r code/requirements.txt

# 2. Optional: CPU faithful mode for C3HLM WLS solver (PyAMG)
pip install -r code/c3hlm_py/requirements_c3hlm.txt

# 3. Optional: Downstream bottle detection & COCOeval (RF-DETR 1.13.0, Ultralytics 8.3.230)
pip install -r requirements_detection.txt
```

**Core Enhancement ([`code/requirements.txt`](code/requirements.txt))**: `torch>=2.3,<3`, `numpy>=1.24,<3`, `Pillow>=10,<13`, `PyYAML>=6,<7`, `scipy>=1.10,<2`, `scikit-image>=0.21,<1`, `matplotlib>=3.7,<4`, `pandas>=2.0,<3`, `tqdm>=4.65,<5`.
**Detection ([`requirements_detection.txt`](requirements_detection.txt))**: `rfdetr==1.13.0` (exact version asserted in Notebook 04), `ultralytics==8.3.230`, `pycocotools>=2.0.7`, `opencv-python>=4.8,<5`, `huggingface-hub>=0.20`, `torchvision>=0.18`.

---

## 4. Datasets & Acquisition

Raw images (~`our_dataset` `15.2 MB` + `our_dataset_2` `16.3 MB` + `NUIPUI` `~105 MB`) are excluded from this lightweight module due to size and third-party distribution terms:

| Dataset | Purpose | Size / Composition | Acquisition & Placement |
| :--- | :--- | :--- | :--- |
| **NUIPUI** | Zero-DCE training, ablation & quantitative testing (`256×256` bilinear RGB) | **1,200 pairs** across `LD-1`–`LD-6` (200/category). Verified fixed split in [`splits/NUIPUI_splits.csv`](splits/NUIPUI_splits.csv): **960 train (80%) / 120 val (10%) / 120 test (10%)** (`160/20/20` per `LD` category).* | Obtain the public NUIPUI dataset via the official repository [**`Hou-Guojia/NUIPUI`**](https://github.com/Hou-Guojia/NUIPUI) (Ma et al., *Digital Signal Processing* 2025; Google Drive & Baidu Cloud links hosted in upstream README; non-commercial academic use) and extract under `datasets/NUIPUI/NUIPUI/{NUI Images,Raw Images}/LD-1..LD-6/`. |
| **Self-Collected Set 1 (`our_dataset`)** | Qualitative real underwater evaluation | 25 `.JPG` images (`15.2 MB`, no GT labels) | Distributed via the unified team repository / course project Drive archive (`Supernova1114/ECE-253-Project` root `datasets/` folder or shared project Drive release); place JPGs in `datasets/our_dataset/`. |
| **Self-Collected Bottle Set 2 (`our_dataset_2`)** | Qualitative + downstream bottle detection benchmark | 33 `.JPG` images (`4608×3456`, `16.3 MB`); **26 images** (`MICR0001`–`MICR0028` excl. `0006, 0017`) annotated with bottles | Distributed via the unified team repository / course project Drive archive; place JPGs in `datasets/our_dataset_2/` (or symlink if stored at unified repo root: `ln -s ../../datasets/our_dataset_2 datasets/our_dataset_2`, or pass `--dataset-root /path/to/datasets` for CLI scripts). |
| **Annotations (`v1` & `v2`)** | Ground-truth bottle labels (26 `MICR` images) | **v1 (legacy)**: `87` bottles (`26` YOLO `.txt` + COCO JSON); **v2 (final)**: `92` bottles (`26` YOLO `.txt` + COCO JSON) | **Both bundled**: Legacy v1 in [`datasets/annotations/`](datasets/annotations/classes.txt) & [`results/bottle_joint_rfdetr_v1/ground_truth.json`](results/bottle_joint_rfdetr_v1/ground_truth.json); Authoritative final v2 in [`datasets/annotations_v2/`](datasets/annotations_v2/ground_truth_v2.json). |

> *Notes*:
> 1. **NUIPUI Split Verification**: Earlier project draft notes referred to a `70/15/15` split; direct verification of [`splits/NUIPUI_splits.csv`](splits/NUIPUI_splits.csv) confirms the exact fixed stratified split used by all experiments is **960 train / 120 val / 120 test (80% / 10% / 10%)**.
> 2. **V1 vs. V2 Ground Truth Policy**: Legacy **v1 (87 bottles)** annotations and v1 RF-DETR reference CSVs are preserved intentionally so historical cells in Notebooks `02`–`04` and the v1→v2 parity check (`04` Cells 17–18) execute without breaking statistical continuity; all unified comparisons and Final Report numbers use **v2 (92 bottles)**.

---

## 5. Model Weights & Placement

| Model / Weights | Included in Repo? | Details & Placement |
| :--- | :---: | :--- |
| **Original Zero-DCE (Scratch)** | **Yes** (`1.25 MB`) | [`checkpoints/zero_dce_scratch_seed42_l4/best.pth`](checkpoints/zero_dce_scratch_seed42_l4/best.pth) — `79,416` params; best val checkpoint at **Epoch 1** of 200-epoch run (`16.2554 dB`). |
| **Modified Zero-DCE Phase 1 (D)** | **Yes** (`1.27 MB`) | [`checkpoints/exp_D/best.pth`](checkpoints/exp_D/best.pth) — `79,416` params; 60-epoch run (`20→60` via `--resume`), best at **Epoch 60** (`17.8621 dB`). |
| **Modified Zero-DCE Phase 2 (H1)** | **Yes** (`1.27 MB`) | [`checkpoints/exp_H1/best.pth`](checkpoints/exp_H1/best.pth) — `79,416` params; 60-epoch run (`20→60` via `--resume`), best at **Epoch 56** (`18.8521 dB`). |
| **Official Zero-DCE (`Epoch99.pth`)** | **No** *(CC BY-NC 4.0)* | Download from the [official Zero-DCE repository](https://github.com/Li-Chongyi/Zero-DCE) and place at `checkpoints/official/Epoch99.pth` (or pass `--official-weights`). Omitted gracefully if absent. |
| **RF-DETR Large (`rf-detr-large-2026.pth`)** | **No** *(~130 MB)* | Auto-downloaded by `rfdetr==1.13.0` on `RFDETRLarge(pretrain_weights="rf-detr-large-2026.pth")`. |
| **YOLO11m (`38.8 MB`) / YOLO11x (`109.3 MB`)** | **No** *(Ultralytics)* | Auto-downloaded by `ultralytics==8.3.230` into `checkpoints/yolo/` in both Notebook 02 and standalone Notebook 03. |
| **MBARI YOLOv8x (`130.4 MB`)** | **No** *(FathomNet)* | Auto-downloaded via `huggingface_hub` (`FathomNet/trash-detector`: `trash_mbari_09072023_640imgsz_50epochs_yolov8.pt`). |

---

## 6. Zero-DCE Methodology (Original, Phase 1 D, Phase 2 H1)

All Zero-DCE variants share the identical 7-layer symmetric U-like convolutional `enhance_net_nopool` (`79,416` parameters, 8 iterative quadratic enhancement steps $x_{k+1} = x_k + A_k (x_k^2 - x_k)$), trained from `N(0, 0.02)` initialization at `256×256` (`batch_size=16`, Adam `lr=1e-4`, `grad_clip=0.1`, `seed=42`) using only degraded NUIPUI training images:

- **Original Scratch (`config.yaml`)**: $E=0.60$, $w_{\text{spa}}=1$, $w_{\text{exp}}=10$, $w_{\text{col}}=5$, $w_{\text{tv}}=200$. On NUIPUI, `E=0.60` over-brightens underwater dark backgrounds (`PSNR` drops from **Epoch 1** `16.26 dB` to Epoch 200 `11.97 dB`), explaining why the best checkpoint (`best.pth`) occurred at **Epoch 1** rather than Epoch 200.
- **Phase 1 D (`configs/exp_D.yaml`, trained 60 epochs via `--resume`)**: Lowers exposure target to $E=0.40$ and reduces gray-world color constancy weight $w_{\text{col}}=1.0$ (retaining $w_{\text{spa}}=1, w_{\text{exp}}=10, w_{\text{tv}}=200$). Stabilizes convergence (`Epoch 60` val `PSNR = 17.86 dB`, test `18.10 dB`).
- **Phase 2 H1 (`configs/exp_H1.yaml`, trained 60 epochs via `--resume`)**: Gray-world color constancy penalizes natural aquatic color asymmetry, while dropping color loss entirely (`exp_F`, $w_{\text{col}}=0$) diverges after Epoch 2 (`7.25 dB` at Ep 20). Phase 2 introduces [`ChromaticityPreservationLoss`](code/losses.py) ($w_{\text{col}}=0.0, w_{\text{chr}}=1.0$, $E=0.40$), preserving normalized RGB chromaticity vectors $\mathbf{c} = I / (\sum_c I_c + \epsilon)$. Extended to 60 epochs, **best checkpoint at Epoch 56** achieves `18.85 dB` val PSNR and **`19.16 dB` test PSNR**.

> **Reproducibility Warning**: `code/configs/exp_D.yaml` and `code/configs/exp_H1.yaml` retain the initial screening budget `epochs: 20`. Final weights were trained to **60 epochs** using `--epochs 60 --resume` (recorded in `logs/exp_D/config.yaml` and `logs/exp_H1/config.yaml`).

---

## 7. Complete Zero-DCE Ablation & NUIPUI Test Results

Full CSVs: [`results/summary/01_zero_dce_ablation_phase1_phase2.csv`](results/summary/01_zero_dce_ablation_phase1_phase2.csv) and [`results/summary/02_nuipui_final_comparison.csv`](results/summary/02_nuipui_final_comparison.csv).

### 7.1 Validation Ablation Studies (120 NUIPUI Validation Pairs)

| Run | Phase | YAML / Actual Ep | $E$ / Mode (`patch`) | $(w_{\text{col}}, w_{\text{chr}})$ | Best Ep (≤20) | Val PSNR (≤20) | Best Ep (Full) | Val PSNR (Full) | Val SSIM (Full) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zero_dce_scratch_seed42_l4` | Baseline | `200 / 200` | `0.60` / `original` (16) | `(5.0, 0)` | 1 | 16.2554 | **1** | 16.2554 | 0.7822 |
| `exp_A` | Phase 1 | `20 / 20` | `0.35` / `original` (16) | `(5.0, 0)` | 16 | 16.3593 | 16 | 16.3593 | 0.7840 |
| `exp_B` | Phase 1 | `20 / 20` | `0.40` / `original` (16) | `(5.0, 0)` | 10 | 17.1236 | 10 | 17.1236 | 0.8103 |
| `exp_C` | Phase 1 | `20 / 20` | `0.35` / `original` (16) | `(1.0, 0)` | 18 | 17.6019 | 18 | 17.6019 | 0.8182 |
| **`exp_D`** *(Phase 1 Select)* | Phase 1 | `20 / 60` | `0.40` / `original` (16) | `(1.0, 0)` | 14 | 17.8098 | **60** | 17.8621 | 0.8264 |
| `exp_E` | Phase 2 | `20 / 20` | `0.60` / `original` (16) | `(1.0, 0)` | 1 | 16.4717 | 1 | 16.4717 | 0.7981 |
| `exp_F` | Phase 2 | `20 / 20` | `0.40` / `original` (16) | `(0.0, 0)` | 2 | 16.7666 | 2 | 16.7666 *(div→7.25)* | 0.7982 *(div→0.25)* |
| `exp_G` | Phase 2 | `20 / 20` | `0.40` / `original` (32) | `(1.0, 0)` | 14 | 17.7645 | 14 | 17.7645 | 0.8263 |
| **`exp_H1`** *(Final Model)* | Phase 2 | `20 / 60` | `0.40` / `original` (16) | `(0.0, 1.0)` | **17** | **18.7422** | **56** | **18.8521** | **0.8411** |
| `exp_H2` | Phase 2 | `20 / 20` | `0.40` / `original` (16) | `(0.0, 5.0)` | 19 | 18.5555 | 19 | 18.5555 | 0.8373 |
| `exp_I1` | Phase 2 | `20 / 20` | `0.40` / `margin` (0.08) | `(1.0, 0)` | 14 | 17.2323 | 14 | 17.2323 | 0.8138 |
| `exp_I2` | Phase 2 | `20 / 20` | `0.40` / `adaptive` ($\gamma$=0.3) | `(1.0, 0)` | 14 | 17.7398 | 14 | 17.7398 | 0.8256 |
| `exp_J1` | Phase 2 | `20 / 20` | `0.40` / `margin` (0.08) | `(0.0, 1.0)` | 19 | 18.1760 | 19 | 18.1760 | 0.8323 |
| `exp_J2` | Phase 2 | `20 / 20` | `0.40` / `adaptive` ($\gamma$=0.3) | `(0.0, 1.0)` | 17 | 18.7046 | 17 | 18.7046 | 0.8407 |

<p align="center">
  <img src="figures/ablation/val_psnr_comparison.png" width="48%" alt="Phase 1 Validation PSNR" />
  <img src="figures/ablation/val_ssim_comparison.png" width="48%" alt="Phase 1 Validation SSIM" />
</p>

### 7.2 Held-Out NUIPUI Test Results (120 Test Pairs, `256×256`)

| Method | Best Ckpt Epoch | PSNR Mean ± Std (dB) | SSIM Mean ± Std | Mean Time (ms) | Timing Device |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Input (Degraded) | — | 13.0916 ± 2.2791 | 0.5700 ± 0.1794 | 0.11 | CPU copy |
| MSR (`baselines.py`) | — | 8.8923 ± 3.1812 | 0.5745 ± 0.1938 | 756.25 | Host CPU (L4 VM) |
| Adaptive MSR (`baselines.py`) | — | 10.7489 ± 4.1117 | 0.6197 ± 0.2046 | 767.29 | Host CPU (L4 VM) |
| Official Zero-DCE (`Epoch99`) | External | 17.9910 ± 2.6921 | 0.8130 ± 0.0991 | 2.63 | NVIDIA L4 GPU |
| Original Scratch (`200 ep`) | **1** | 16.2326 ± 1.7560 | 0.7673 ± 0.1399 | 2.22 | NVIDIA L4 GPU |
| Modified Zero-DCE Phase 1 (D) | **60** | 18.1031 ± 2.1080 | 0.8194 ± 0.1034 | 2.14 | NVIDIA L4 GPU |
| **Modified Zero-DCE Phase 2 (H1)** | **56** | **19.1582 ± 2.7734** | **0.8336 ± 0.1033** | **2.18** | NVIDIA L4 GPU |

<p align="center">
  <img src="figures/nuipui/overall_psnr_mean.png" width="48%" alt="NUIPUI Overall PSNR" />
  <img src="figures/nuipui/overall_ssim_mean.png" width="48%" alt="NUIPUI Overall SSIM" />
</p>
<p align="center">
  <img src="figures/nuipui/nuipui_LD-1_7.png" width="90%" alt="Qualitative comparison on NUIPUI LD-1" />
  <img src="figures/independent/our_dataset_2_01_MICR0001.png" width="90%" alt="Qualitative comparison on self-collected bottle set" />
</p>

---

## 8. Adaptive MSR, Fast Pyramid & Fast FFT Algorithms

- **Multi-Scale Retinex (`MSR`)**: Over equal weights on $\sigma \in \{15, 80, 250\}$ (reflected boundary, Gaussian truncated at $4\sigma$, $\epsilon = 10^{-6}$), each channel computes $\text{mean}_\sigma[\log(I+\epsilon) - \log(G_\sigma * I + \epsilon)]$, followed by independent `[1%, 99%]` percentile stretch to `[0, 1]`.
- **Adaptive MSR**: Blends MSR with the original input based on local luminance $L = G_{15} * Y$ ($Y = 0.2126 R + 0.7152 G + 0.0722 B$):
  $$w = \text{clip}(1 - L, 0, 1)^{0.8}, \quad \text{output} = \text{clip}\big(w \cdot \text{MSR}(I) + (1 - w) \cdot I,\, 0, 1\big)$$
- **Fast Pyramid (`fast_adaptive_msr.py`)**: Replaces dense large-radius Gaussian convolutions ($\sigma=80, 250$, kernel radii up to 1,000 px) with separable `2×` downsampling pyramids whenever reduced $\sigma / 2^k \ge \text{min\_coarse\_sigma}$ (`5.0`), blurring at coarse scale and upsampling with bilinear interpolation. Preserves exact $\sigma=15$ separable convolution and exact reflected boundaries.
- **Fast FFT (`fast_adaptive_msr.py`)**: Explicitly pads the image via reflection padding of radius $\lceil 4\sigma \rceil$ and computes exact separable Gaussian blurs in Fourier space via `torch.fft.rfft2` / `irfft2`.

---

## 9. Computational Complexity, Runtime & Fidelity Benchmarks

**Complexity at megapixel resolution ($H \times W$, largest $\sigma = 250$, kernel span $k = 2\lceil 4\sigma \rceil + 1 = 2001$)**:
- Original Separable Spatial CPU (`scipy.ndimage.gaussian_filter`): $\mathcal{O}(H W \cdot \sum \sigma_i)$, dominated by $2001$-tap 1D passes on 3 RGB channels (`~190 s` at `4608×3456`).
- **Fast Pyramid**: Reduces coarse scale spatial count by $4^d$ (pyramid level $d$), giving overall $\mathcal{O}(H W)$ with a small constant factor (**algorithmic acceleration**).
- **Fast FFT**: Reduces 2D spatial filter dependence on kernel size to $\mathcal{O}(H W \log(H W))$ via FFT (**algorithmic transformation** + **GPU parallelism**), matching exact reflected-boundary spatial convolution to floating-point precision.

All benchmark numbers are recorded under **strictly separated protocols** in [`results/summary/03_fast_adaptive_msr_benchmark.csv`](results/summary/03_fast_adaptive_msr_benchmark.csv):

| Protocol & Scope | Method | Hardware | Mean Time (s) | Speedup Breakdown | MAE | PSNR (dB) | Exact 8-bit Match |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **P1: Single 4K Image** (`MICR0011`, cold float32 ref, NB 04 C20) | Original Adaptive MSR | Colab 2-vCPU | 190.697 | 1.00× (Baseline) | 0 | ∞ | 100.00% |
| | Fast Pyramid | Colab 2-vCPU | 5.231 | **36.45× (Pure Algorithmic)** | 1.84e-5 | 92.14 | 99.5306% |
| | Fast Pyramid | Tesla T4 GPU | 1.163 | **163.92× total** (4.50× HW vs Pyr CPU) | 1.84e-5 | 92.15 | 99.5308% |
| | Fast FFT | Tesla T4 GPU | 1.393 | **136.88× total** (3.75× HW vs Pyr CPU) | **2.32e-7** | **130.61** | **99.9941%** |
| **P2: All 26 4K Images** (`4608×3456`, steady loop vs 8-bit PNG ref, NB 04 C21) | Fast Pyramid | Colab 2-vCPU | 4.385 *(114.00 s tot)* | 1.00× Pyr CPU | 3.14e-5 | 70.20 | 99.200% *(100% ±1)* |
| | Fast Pyramid | Tesla T4 GPU | **0.348** *(9.04 s tot)* | **12.61× HW** (vs Pyr CPU) | 3.14e-5 | 70.20 | 99.200% *(100% ±1)* |
| | Fast FFT | Tesla T4 GPU | 0.493 *(12.81 s tot)* | **8.90× HW** (vs Pyr CPU) | **2.35e-7** | **90.63** | **99.994%** *(100% ±1)* |
| **P3: Batch CLI** (`postprocess_adaptive_msr.py`, 26 imgs, excl. PNG I/O) | Fast Pyramid | Colab CPU (`threads=2`) | 5.546 *(wall 8.92 s)* | Algorithmic CPU CLI | — | — | — |
| **P4: Native 4K Export** (26 imgs, L4 VM, NB 02 C10–12) | Original Adaptive MSR | L4 VM Host CPU | 187.486 | — | — | — | — |
| | Modified Zero-DCE H1 (`768×768` tiled) | NVIDIA L4 GPU | **0.823** | — | — | — | — |

---

## 10. Downstream Bottle Detection Evaluation Protocol & v2 Results

All unified downstream detection metrics are re-evaluated on **GT v2** ([`datasets/annotations_v2/ground_truth_v2.json`](datasets/annotations_v2/ground_truth_v2.json): **26 images, 92 bottles**, `category_id=1`) with:
- **COCO Metrics**: `pycocotools.COCOeval` (`AP50` and `AP50:95` across 101 recall points, prediction score cutoff `0.001`, `maxDets=100`).
- **Fixed-Threshold Matching**: Score `>= 0.25`, descending score greedy 1-to-1 per-image assignment at `IoU >= 0.50`, reporting `TP`, `FP`, `FN`, `Precision`, `Recall`, `F1`, and matched-box `Mean_IoU`.

Full consolidated tables (never mixing incompatible protocols):
- RF-DETR Large (all 25 pipelines): [`results/summary/04_rfdetr_v2_all_methods.csv`](results/summary/04_rfdetr_v2_all_methods.csv)
- YOLO11m / YOLO11x (`rect=False`, `rect=True`, `Tiled-1536`): [`results/summary/05_yolo_v2_results.csv`](results/summary/05_yolo_v2_results.csv)
- MBARI YOLOv8x (`trash` semantic caveat): [`results/summary/06_mbari_v2_results.csv`](results/summary/06_mbari_v2_results.csv)

### 10.1 Key Single-Stage Findings on GT v2 (26 Images, 92 Bottles)

| Detector & Protocol | Method | TP | FP | FN | Precision | Recall | F1 | AP50 (v2) | AP50:95 (v2) | Mean IoU | AP50 (v1, 87) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF-DETR Large** (`rfdetr==1.13.0`) | Original | 24 | 12 | 68 | 0.6667 | 0.2609 | 0.3750 | 0.4128 | 0.2104 | 0.7611 | 0.4345 |
| | **Adaptive MSR** *(Best Overall)* | **32** | 25 | **60** | 0.5614 | **0.3478** | **0.4295** | **0.4436** | **0.2345** | 0.7670 | 0.4641 |
| | MSR | 28 | 22 | 64 | 0.5600 | 0.3043 | 0.3944 | 0.3938 | 0.1953 | 0.7645 | 0.4100 |
| | Scratch Zero-DCE | 26 | 10 | 66 | 0.7222 | 0.2826 | 0.4062 | 0.3871 | 0.1922 | 0.7726 | 0.4075 |
| | Modified Zero-DCE Phase 1 (D) | 19 | 10 | 73 | 0.6552 | 0.2065 | 0.3140 | 0.3261 | 0.1728 | 0.7781 | 0.3459 |
| | Modified Zero-DCE Phase 2 (H1) | 16 | 11 | 76 | 0.5926 | 0.1739 | 0.2689 | 0.2870 | 0.1540 | 0.7755 | 0.3018 |
| | Official Zero-DCE (`Epoch99`) | 12 | 7 | 80 | 0.6316 | 0.1304 | 0.2162 | 0.2931 | 0.1507 | 0.7801 | 0.3098 |
| | UDCP | 23 | 14 | 69 | 0.6216 | 0.2500 | 0.3566 | 0.4193 | 0.2312 | **0.8071** | 0.4427 |
| | Color Correction (CC) | 21 | 12 | 71 | 0.6364 | 0.2283 | 0.3360 | 0.4110 | 0.2037 | 0.7702 | 0.4327 |
| **YOLO11m-640** (`rect=False`) | Original → **Adaptive MSR** | 6 → 12 | 2 → 4 | 86 → 80 | 0.750 → 0.750 | 0.065 → 0.130 | 0.120 → 0.222 | 0.1057 → **0.2410** | 0.0455 → **0.1197** | 0.7505 | 0.1079 → 0.2543 |
| **YOLO11x-640** (`rect=False`) | Original → **MSR** | 11 → 12 | 3 → 3 | 81 → 80 | 0.786 → 0.800 | 0.120 → 0.130 | 0.208 → 0.224 | 0.2009 → **0.2510** | 0.1026 → **0.1240** | 0.7914 | 0.2097 → 0.2618 |
| **YOLO11x-640-joint** (`rect=True`)* | Original (`rect=True`) → **UDCP** | 12 → 12 | 4 → 2 | 80 → 80 | 0.750 → 0.857 | 0.130 → 0.130 | 0.222 → **0.226** | 0.1980 → **0.2064** | 0.1049 → **0.1203** | 0.8758 | 0.2069 → 0.2155 |

> *Protocol Warnings*:
> 1. **Legacy GT v1 (`87` bottles) vs. Final GT v2 (`92` bottles)**: Legacy **v1** labels ([`datasets/annotations/`](datasets/annotations/classes.txt), [`results/bottle_joint_rfdetr_v1/ground_truth.json`](results/bottle_joint_rfdetr_v1/ground_truth.json), and v1 reference CSVs) are preserved intact so historical runs in Notebooks `02`–`04` remain reproducible without altering `87`-bottle assertions; all unified metrics in `results/summary/` use **GT v2 (92 bottles)**.
> 2. **YOLO11x `rect=True` vs `rect=False`**: Notebook 02 passed `rect=False` (`640×640`, PIL), whereas Notebook 03 defaulted to `rect=True` (`640×480` letterbox, OpenCV). Never merge raw metrics across those two runs.
> 3. **MBARI YOLOv8x Semantic Caveat**: `FathomNet/trash-detector` predicts generic marine `trash` (class 0), counting non-bottle marine debris as FPs against bottle GT, and exceeds `100 dets/img` under Tiled-1536 inference (truncated by COCO `maxDets=100`). See [`06_mbari_v2_results.csv`](results/summary/06_mbari_v2_results.csv).
> 4. **Corrupted Legacy File Excluded**: An early historical `results/bottle_yolo_v1/model_comparison.csv` duplicated YOLO11m columns into YOLO11x (`Delta_* == 0.0`) and was excluded cleanly.

<p align="center">
  <img src="figures/detection_v2/illumination_metrics_v2.png" width="52%" alt="RF-DETR v2 Metrics Comparison" />
  <img src="figures/detection_v2/illumination_detection_grid_v2.jpg" width="85%" alt="Qualitative Detection Grid (v2)" />
</p>

---

## 11. Combined Multi-Stage Enhancement Experiments

All multi-stage RF-DETR Large v2 results are summarized in [`results/summary/07_combined_two_and_three_stage_v2.csv`](results/summary/07_combined_two_and_three_stage_v2.csv):

| Stage & Pipeline | TP | FP | FN | Precision | Recall | F1 | AP50 (v2) | AP50:95 (v2) | Δ AP50 vs Orig | Δ AP50 vs Stage 1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`Original`) | 24 | 12 | 68 | 0.6667 | 0.2609 | 0.3750 | 0.4128 | 0.2104 | 0.0000 | — |
| **Two-Stage (Classical)**: **`CC → UDCP`** | **26** | 15 | **66** | 0.6341 | **0.2826** | **0.3910** | **0.4233** | **0.2314** | **+0.0105** | +0.0123 |
| Two-Stage (Classical): `UDCP → CC` | 26 | 18 | 66 | 0.5909 | 0.2826 | 0.3824 | 0.4120 | 0.2152 | -0.0009 | -0.0073 |
| Single Teammate: `Ancuti` | 13 | 14 | 79 | 0.4815 | 0.1413 | 0.2185 | 0.2241 | 0.1133 | -0.1887 | — |
| Single Teammate: `UIEC2Net` | 12 | 16 | 80 | 0.4286 | 0.1304 | 0.2000 | 0.2175 | 0.1054 | -0.1954 | — |
| Single Teammate: `C3HLM` | 26 | 19 | 66 | 0.5778 | 0.2826 | 0.3796 | 0.3868 | 0.2134 | -0.0261 | — |
| Single Teammate: `USUIR` | 25 | 16 | 67 | 0.6098 | 0.2717 | 0.3759 | 0.3638 | 0.2038 | -0.0490 | — |
| Two-Stage: `Ancuti → Adaptive MSR` | 17 | 21 | 75 | 0.4474 | 0.1848 | 0.2615 | 0.2115 | 0.0874 | -0.2013 | -0.0126 |
| Two-Stage: `Ancuti → Zero-DCE H1` | 8 | 10 | 84 | 0.4444 | 0.0870 | 0.1455 | 0.1796 | 0.0872 | -0.2333 | -0.0446 |
| Two-Stage: `UIEC2Net → Adaptive MSR` | 9 | 15 | 83 | 0.3750 | 0.0978 | 0.1552 | 0.1868 | 0.0788 | -0.2261 | -0.0307 |
| Two-Stage: `UIEC2Net → Zero-DCE H1` | 9 | 12 | 83 | 0.4286 | 0.0978 | 0.1593 | 0.1574 | 0.0713 | -0.2555 | -0.0601 |
| Two-Stage: `C3HLM → Adaptive MSR` | 11 | 18 | 81 | 0.3793 | 0.1196 | 0.1818 | 0.1352 | 0.0501 | -0.2776 | -0.2515 |
| Two-Stage: `C3HLM → Zero-DCE H1` | 21 | 17 | 71 | 0.5526 | 0.2283 | 0.3231 | 0.2928 | 0.1596 | -0.1200 | -0.0939 |
| Two-Stage: `USUIR → Adaptive MSR` | 12 | 10 | 80 | 0.5455 | 0.1304 | 0.2105 | 0.1808 | 0.0703 | -0.2321 | -0.1830 |
| Two-Stage: `USUIR → Zero-DCE H1` | 16 | 16 | 76 | 0.5000 | 0.1739 | 0.2581 | 0.2499 | 0.1342 | -0.1629 | -0.1139 |
| **Three-Stage Interm.**: `Ancuti → C3HLM` | — | — | — | — | — | — | **`NOT_RUN`** | — | — | — |
| **Three-Stage**: `Ancuti → C3HLM → Adaptive MSR` | 9 | 10 | 83 | 0.4737 | 0.0978 | 0.1622 | 0.1458 | 0.0756 | -0.2670 | -0.0783 vs Ancuti |
| **Three-Stage**: `Ancuti → C3HLM → Zero-DCE H1` | 16 | 26 | 76 | 0.3810 | 0.1739 | 0.2388 | 0.2260 | 0.1133 | -0.1869 | +0.0019 vs Ancuti |

> *Key Finding*: While `Phase 2 H1` maximizes paired perceptual PSNR/SSIM (`19.16 dB`), chaining strong enhancement stages (especially global tone shifts from `Ancuti`/`UIEC2Net` followed by `Adaptive MSR`/`Zero-DCE H1`) amplifies background texture noise and domain shift relative to COCO-pretrained detectors, degrading detection AP—whereas standalone **Adaptive MSR** (`+3.08% AP50`, `0.4436`) and gentle **Color Correction → UDCP** (`+1.05% AP50`, `0.4233`) improve recall without inducing excessive domain distortion.

<p align="center">
  <img src="figures/detection_v2/three_artifact_comparison.png" width="52%" alt="Three-Stage Quantitative Chart" />
  <img src="figures/detection_v2/combined_detection_grid_v2.jpg" width="85%" alt="Three-Stage Detection Grid (v2)" />
</p>

---

## 12. Colab Notebook Execution Order & Prerequisites

Update the top `PROJECT` / `ROOT` path in each notebook if cloned locally or nested under `artifact_nonuniform_illumination/`. Install [`code/requirements.txt`](code/requirements.txt) for Notebook `01` and [`requirements_detection.txt`](requirements_detection.txt) for Notebooks `02`–`04`.

| Step | Notebook | Role | Required Inputs & Execution Prerequisites |
| :---: | :--- | :--- | :--- |
| 1 | [`notebooks/01_ZeroDCE_Training_and_Evaluation.ipynb`](notebooks/01_ZeroDCE_Training_and_Evaluation.ipynb) | Train & evaluate Zero-DCE Scratch, Phase 1 (A–D), Phase 2 (E–J2) | **Inputs**: NUIPUI dataset (`1,200` pairs in `datasets/NUIPUI/`) + `splits/NUIPUI_*.csv` (bundled); `our_dataset/` + `our_dataset_2/` for qualitative checks; optional `Epoch99.pth`.<br>**Notes**: Stages NUIPUI on `/content/ECE253_data/datasets`; extends `exp_D` & `exp_H1` via `--epochs 60 --resume`. |
| 2 | [`notebooks/02_Bottle_Detection_Evaluation.ipynb`](notebooks/02_Bottle_Detection_Evaluation.ipynb) | Export native `4608×3456` PNGs + evaluate YOLO11m/x (`rect=False`) | **Inputs**: `datasets/our_dataset_2/` (33 JPGs), `datasets/annotations/` (legacy GT v1, 87 bottles, bundled), `checkpoints/exp_H1/best.pth` (bundled).<br>**Ordering**: **Must run the `ece253_tiled_inference.py` cell before the `ece253_bottle_export.py` cell** (`/tmp/` module dependency). Auto-downloads `yolo11m.pt` & `yolo11x.pt`. Exports `results/bottle_native_final/` consumed by Step 3 Cells 10–11. |
| 3 | [`notebooks/03_Joint_Enhancement_and_Detection.ipynb`](notebooks/03_Joint_Enhancement_and_Detection.ipynb) | Classical CC/UDCP, YOLO11x (`rect=True`), MBARI YOLOv8x, Tiled-1536, RF-DETR illumination baseline | **Inputs**: `datasets/our_dataset_2/` (33 JPGs) & `datasets/annotations/` (legacy GT v1, 87 bottles, bundled).<br>**Standalone Fixes**: Cell 01 now **auto-downloads `yolo11x.pt`** if Step 2 was not run first (MBARI & RF-DETR also auto-download); **Cells 10–11** require `results/bottle_native_final/` PNGs from Step 2. Pin `rfdetr==1.13.0`; keep `rect=True` & MBARI `trash` metrics strictly separate from Step 2. |
| 4 | [`notebooks/04_Team_Combined_Pipeline.ipynb`](notebooks/04_Team_Combined_Pipeline.ipynb) | Fast Adaptive MSR & C3HLM benchmarks, two/three-stage pipelines, RF-DETR v1→v2 eval | **Offline V1→V2 Ready (Cells 17–19)**: Uses bundled v1 GT (`results/bottle_joint_rfdetr_v1/ground_truth.json`), v1 reference CSVs, GT v2 (`datasets/annotations_v2/`), and all 25 RF-DETR prediction JSONs — runs without GPU inference.<br>**Full End-to-End**: Needs `our_dataset_2/`, Step 2's `results/bottle_native_final/`, and external teammate PNGs (`Ancuti`, `UIEC2Net`, `USUIR`); `C3HLM` runs via `code/c3hlm_py/`. Intermediate `Ancuti → C3HLM` RF-DETR v2 marked `NOT_RUN`. |

---

## 13. CLI Reproduction Commands & Known Limitations

Run commands from the [`code/`](code/README.md) directory (override `--project-root` and `--dataset-root` for local or Colab runs):

```bash
cd code

# 1. Lightweight CPU unit & numerical parity verification
python self_test.py --integration
python test_fast_adaptive_msr.py

# 2. Reproduce Phase 2 H1 training (20-ep initial + extend to 60-ep final)
python train.py --config configs/exp_H1.yaml --project-root .. --dataset-root /path/to/datasets --device cuda --epochs 20 --run-name exp_H1_repro
python train.py --config configs/exp_H1.yaml --project-root .. --dataset-root /path/to/datasets --device cuda --epochs 60 --run-name exp_H1_repro --resume ../checkpoints/exp_H1_repro/last.pth

# 3. Unified 6-method NUIPUI comparison (supports both Phase 1 D and Phase 2 H1 natively)
python compare_methods.py \
  --project-root .. \
  --dataset-root /path/to/datasets \
  --modified-checkpoint ../checkpoints/exp_H1/best.pth \
  --modified-objective phase2_H1 \
  --device cuda --image-size 256 --output-name final_comparison_phase2_H1 --skip-ablation

# 4. Diagnostics & cross-split reference duplicate check
python diagnostics.py --project-root .. --dataset-root /path/to/datasets --modified ../checkpoints/exp_H1/best.pth --device cuda

# 5. Fast Adaptive MSR batch post-processing (GPU Pyramid or FFT)
python postprocess_adaptive_msr.py --input-dir /path/to/images --output-dir /path/to/out --mode fft --device cuda

# 6. C3HLM CUDA gpu_fast restoration & synthetic/real validation
python -m c3hlm_py.cli --input-dir /path/to/images --output-dir /path/to/out --mode gpu_fast --max-size 2048 --keep-size
python -m c3hlm_py.validate --synthetic
```

### Known Limitations
- **Teammate Algorithms External**: `Ancuti`, `UIEC²-Net`, and `USUIR` source code/weights are not included; only `C3HLM` ([`code/c3hlm_py/`](code/c3hlm_py/README_c3hlm.md)) is self-contained here.
- **Unexecuted Intermediate Step**: `Ancuti → C3HLM` three-stage intermediate `RF-DETR Large` v2 detection has not yet been executed (`NOT_RUN` in [`04_rfdetr_v2_all_methods.csv`](results/summary/04_rfdetr_v2_all_methods.csv)).
- **Default Notebook Paths**: Colab notebooks default to `/content/drive/MyDrive/ECE253_Project` and should be updated at the top variable cell when cloned locally.
- **Minor v2 Annotation Note**: [`datasets/annotations_v2/validation_report.json`](datasets/annotations_v2/validation_report.json) logs 1 overlapping bottle annotation pair in `MICR0023.txt` (`IoU = 0.6341`) and a 0.069 px edge overshoot in `MICR0021.txt` (`y2_norm = 1.00002`), retained unchanged to preserve exact v2 comparability.

---

## 14. References, Third-Party Attribution & Licensing

### Enhancement & Restoration Methods
- **Zero-DCE**: C. Guo, C. Li, J. Guo, C. C. Loy, J. Hou, S. Kwong, and R. Cong, *"Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement"*, Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), pp. 1780–1789, 2020. DOI: [10.1109/CVPR42600.2020.00185](https://doi.org/10.1109/CVPR42600.2020.00185) | [Official Repo](https://github.com/Li-Chongyi/Zero-DCE) *(CC BY-NC 4.0 for academic research; `Epoch99.pth` is not bundled)*.
- **Multi-Scale Retinex (MSR)**: D. J. Jobson, Z. Rahman, and G. A. Woodell, *"A Multiscale Retinex for Bridging the Gap Between Color Images and the Human Observation of Scenes"*, IEEE Trans. Image Processing, vol. 6, no. 7, pp. 965–976, Jul. 1997. DOI: [10.1109/83.597272](https://doi.org/10.1109/83.597272).
- **C3HLM**: J. Wang, M. Wan, Y. Xu, X. Kong, G. Gu, and Q. Chen, *"Underwater Image Restoration via Constrained Color Compensation and Background Light Color Space-Based Haze-Line Model"*, IEEE Trans. Geoscience and Remote Sensing, vol. 62, art. no. 4211615, pp. 1–15, 2024. | [Official MATLAB Repo](https://github.com/MinjieWan/C3HLM) *(Python/CUDA port implemented in [`code/c3hlm_py/`](code/c3hlm_py/README_c3hlm.md))*.
- **Ancuti (Color Balance and Fusion)**: C. O. Ancuti, C. Ancuti, C. De Vleeschouwer, and P. Bekaert, *"Color Balance and Fusion for Underwater Image Enhancement"*, IEEE Trans. Image Processing, vol. 27, no. 1, pp. 379–393, Jan. 2018. DOI: [10.1109/TIP.2017.2759252](https://doi.org/10.1109/TIP.2017.2759252) *(teammate outputs only)*.
- **UIEC²-Net**: Y. Wang, J. Guo, H. Gao, and H. Yue, *"UIEC²-Net: CNN-based underwater image enhancement using two color space"*, Signal Processing: Image Communication, vol. 96, art. no. 116250, 2021. DOI: [10.1016/j.image.2021.116250](https://doi.org/10.1016/j.image.2021.116250) | [Official Repo](https://github.com/BIGWangYuDong/UWEnhancement) *(teammate outputs only)*.
- **USUIR**: Z. Fu, H. Lin, Y. Yang, S. Chai, L. Sun, Y. Huang, and X. Ding, *"Unsupervised Underwater Image Restoration: From a Homology Perspective"*, Proc. AAAI Conf. Artificial Intelligence (AAAI), vol. 36, no. 1, pp. 643–651, 2022. DOI: [10.1609/aaai.v36i1.19944](https://doi.org/10.1609/aaai.v36i1.19944) | [Official Repo](https://github.com/zhenqifu/USUIR) *(teammate outputs only)*.
- **UDCP**: P. Drews Jr., E. Nascimento, F. Moraes, S. Botelho, and M. Campos, *"Transmission Estimation in Underwater Single Images"*, Proc. IEEE Int. Conf. Computer Vision Workshops (ICCVW), pp. 825–830, 2013. DOI: [10.1109/ICCVW.2013.113](https://doi.org/10.1109/ICCVW.2013.113); journal extension: P. L. J. Drews Jr., E. R. Nascimento, S. S. C. Botelho, and M. F. M. Campos, *"Underwater Depth Estimation and Image Restoration Based on Single Images"*, IEEE Computer Graphics and Applications, vol. 36, no. 2, pp. 24–35, 2016. DOI: [10.1109/MCG.2016.26](https://doi.org/10.1109/MCG.2016.26).

### Datasets & Downstream Object Detectors
- **NUIPUI Dataset (PQGAL-Net)**: J. Ma, M. Wang, G. Hou, W. Zhang, and B. Huang, *"PQGAL-net: Perceptual quality guided generative adversarial learning for non-uniform illumination underwater image enhancement"*, Digital Signal Processing, vol. 160, art. no. 105048, 2025. | [Official Dataset & Repo](https://github.com/Hou-Guojia/NUIPUI) *(non-commercial academic use only)*.
- **RF-DETR**: Roboflow RF-DETR (`rfdetr==1.13.0`, `RFDETRLarge` with `rf-detr-large-2026.pth`) — [Official Repo](https://github.com/roboflow/rf-detr).
- **YOLO11**: Ultralytics YOLO11 (`ultralytics==8.3.230`, `yolo11m.pt`, `yolo11x.pt`) — [Official Repo](https://github.com/ultralytics/ultralytics).
- **MBARI YOLOv8x**: FathomNet / MBARI Marine Trash Detector (`trash_mbari_09072023_640imgsz_50epochs_yolov8.pt`) — [Official Model Card](https://huggingface.co/FathomNet/trash-detector).

### Repository License & Third-Party Assets
- **Module License**: Open-source licensing for the unified team repository (`Supernova1114/ECE-253-Project`) is **pending final team confirmation**; this module inherits the repository-level `LICENSE` selected by the team once finalized.
- **Third-Party Terms**: Upstream datasets and external weights remain governed by their respective licenses (e.g., NUIPUI non-commercial research terms; Zero-DCE CC BY-NC 4.0; Ultralytics AGPL-3.0; Roboflow RF-DETR Apache-2.0; FathomNet/MBARI model terms).

