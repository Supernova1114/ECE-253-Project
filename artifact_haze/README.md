# Artifact 2: Backscattering / Haze

| Method | Type | Paper | Code |
|---|---|---|---|
| C3HLM | Classical (MATLAB) | J. Wang et al., "Underwater Image Restoration via Constrained Color Compensation and Background Light Color Space-Based Haze-Line Model," *IEEE TGRS*, vol. 62, 2024 | `C3HLM/` (from [MinjieWan/C3HLM](https://github.com/MinjieWan/C3HLM)) |
| USUIR | Learned, unsupervised (PyTorch) | Z. Fu et al., "Unsupervised Underwater Image Restoration: From a Homology Perspective," *AAAI*, 2022 | `USUIR/` (from [zhenqifu/USUIR](https://github.com/zhenqifu/USUIR)) |

Both folders contain the authors' code with small compatibility fixes. Every change is marked with
`ECE 253 change` comments (or described at the top of `main.m`), and `SOURCE.txt` records the upstream commit.
Each folder also holds the method's paper (PDF).

```
artifact_haze/
  C3HLM/            MATLAB code (main.m = batch runner)
  USUIR/            PyTorch code + pretrained weights (final_weight/UIEBD_final.pth, RUIE_final.pth)
```

Outputs used for bottle detection go to the shared data folder at the repo root:

| Method | Enhanced images |
|---|---|
| C3HLM | `detection_results/c3hlm_results/custom_bottle_dataset/results/` |
| USUIR | `detection_results/usuir_results/custom_bottle_dataset/J/` (`T/` = transmission map, `A/` = background light) |

Both methods were given the same inputs: images larger than 2048 px are downscaled to 2048 px to fit in memory,
and each result is resized back to the original 4608×3456 so the ground-truth boxes still line up.

## C3HLM on MATLAB Online

Requires the Image Processing Toolbox (`superpixels`, `imadjust`, `makecform`) and the Statistics and Machine
Learning Toolbox (`kmeans`, `quantile`). A UCSD MATLAB license includes both.

1. Go to <https://matlab.mathworks.com> and sign in with your UCSD account.
2. In the **Files** panel, upload the C3HLM code files to the top level of MATLAB Drive: `main.m`, `CCCBLSHL.m`,
   `estimate_airlight.m`, `wls_optimization.m`, `Grayscale_remapping.m`.
3. At the same top level, create an `images/` folder and upload the input images into it. Subfolders are fine,
   e.g. `detection_results/original/custom_bottle_dataset/images/` → `images/custom_bottle_dataset/`.
   ```
   MATLAB Drive/
     main.m, CCCBLSHL.m, estimate_airlight.m, wls_optimization.m, Grayscale_remapping.m
     images/      input images (subfolders allowed)
     results/     created automatically
   ```
4. Optional: edit the settings block at the top of `main.m`:
   - `max_size = 2048` downscales larger images so they fit in memory (0 = off).
   - `keep_size = true` resizes each result back to its input's original size (bicubic), so annotations made on the
     originals still line up.
   - `show_figures = true` also shows input/output side by side.
5. In the Command Window run:
   ```matlab
   main
   ```
   Each image's progress and time is printed. Results are saved as `results/<name>.png`, with the same
   subfolders as `images/` (e.g. `images/custom_bottle_dataset/x.JPG` → `results/custom_bottle_dataset/x.png`).
6. Right-click `results` → **Download**, and copy the bottle results into
   `detection_results/c3hlm_results/custom_bottle_dataset/results/`.

Notes: inputs can be `.bmp/.png/.jpg/.jpeg/.tif` (any letter case). Non-RGB images are skipped with a warning.
Each image runs k-means with 2000 clusters, so expect several seconds or more per image.

A Python/CUDA port of C3HLM (used for the combined pipelines) is in
[`artifact_nonuniform_illumination/code/c3hlm_py/`](../artifact_nonuniform_illumination/code/c3hlm_py/README_c3hlm.md).

## USUIR (Python)

Setup (Python 3.12; the PyTorch build supports RTX 50-series GPUs, and the code falls back to the CPU if no GPU is
found):
```bash
pip install -r artifact_haze/USUIR/requirements.txt
```

Enhance the bottle photos with the UIEB-trained model (the paper's main model). Run from `artifact_haze/USUIR/`:
```bash
cd artifact_haze/USUIR
python eval.py --data_test ../../detection_results/original/custom_bottle_dataset/images \
               --model final_weight/UIEBD_final.pth \
               --output_folder ../../detection_results/usuir_results/custom_bottle_dataset
```

The output folder contains:
- `J/` - **enhanced images** (used for detection)
- `T/` - estimated transmission map (dark = heavy haze)
- `A/` - estimated background light (backscatter veil)

Inputs can be `.png/.jpg/.jpeg/.bmp/.tif`. Outputs are always saved as lossless PNG. `--max_size 2048` (default)
downscales larger images so they fit in GPU memory (0 = full resolution), and `--keep_size` (default on;
`--no-keep_size` to disable) resizes outputs back to the original size. `final_weight/RUIE_final.pth` is an
alternative model trained on turbid, green-cast scenes.

PSNR/SSIM against reference images (only for datasets that have references, e.g. UIEB):
```bash
python measure.py --pred_dir <folder of enhanced images> --label_dir <folder of reference images>
```
Outputs and references are matched by file name (the extension may differ).

## Results on the bottle dataset (IoU ≥ 0.5, 92 bottles)

| Images | Opus 5.5 F1 | Gemini 4 Neon F1 | RF-DETR F1 | Mean IoU (Opus / Gemini / RF-DETR) |
|---|---|---|---|---|
| Original | 0.711 | 0.865 | 0.375 | 0.716 / 0.759 / 0.777 |
| C3HLM | 0.549 | 0.818 | 0.380 | 0.758 / 0.777 / 0.835 |
| USUIR | 0.682 | 0.870 | 0.376 | 0.723 / 0.797 / 0.800 |

Neither method improved detection. USUIR was the least harmful. C3HLM's strong color compensation added false
positives (Opus 15 → 27, Gemini 5 → 12) but gave the tightest boxes. Full table: `evaluation/llm_eval/metrics_iou0.5.md`.
