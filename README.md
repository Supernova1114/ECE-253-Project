# ECE-253-Project

Underwater photo artifact removal (color distortion, backscattering/haze, nonuniform illumination), with the goal
of testing whether removing these artifacts improves underwater bottle detection.

## Artifact 2: Backscattering / Haze

| Method | Type | Paper | Code |
|---|---|---|---|
| C3HLM | Classical (MATLAB) | J. Wang et al., "Underwater Image Restoration via Constrained Color Compensation and Background Light Color Space-Based Haze-Line Model," *IEEE TGRS*, vol. 62, 2024 | `artifact2_haze/C3HLM/` (from [MinjieWan/C3HLM](https://github.com/MinjieWan/C3HLM)) |
| USUIR | Learned, unsupervised (PyTorch) | Z. Fu et al., "Unsupervised Underwater Image Restoration: From a Homology Perspective," *AAAI*, 2022 | `artifact2_haze/USUIR/` (from [zhenqifu/USUIR](https://github.com/zhenqifu/USUIR)) |

Both folders contain the authors' code with small compatibility fixes. Every change is marked with
`ECE 253 change` comments (or described at the top of `main.m`), and `SOURCE.txt` records the upstream commit.

```
artifact2_haze/
  C3HLM/            MATLAB code (main.m = batch runner)
  USUIR/            PyTorch code + pretrained weights (final_weight/)
  dataset_images/
    original/       input images
    c3hlm_results/  C3HLM outputs
    usuir_results/  USUIR outputs (one folder per pretrained model)
```

### C3HLM on MATLAB Online

Requires the Image Processing Toolbox (`superpixels`, `imadjust`, `makecform`) and the Statistics and Machine
Learning Toolbox (`kmeans`, `quantile`). A UCSD MATLAB license includes both.

1. Go to <https://matlab.mathworks.com> and sign in with your UCSD account.
2. In the **Files** panel, upload the C3HLM code files to the top level of MATLAB Drive: `main.m`, `CCCBLSHL.m`,
   `estimate_airlight.m`, `wls_optimization.m`, `Grayscale_remapping.m`.
3. At the same top level, create an `images/` folder and upload the input images into it. Subfolders are fine,
   e.g. `artifact2_haze/dataset_images/original/custom_dataset/` → `images/custom_dataset/`.
   ```
   MATLAB Drive/
     main.m, CCCBLSHL.m, estimate_airlight.m, wls_optimization.m, Grayscale_remapping.m
     images/      input images (subfolders allowed)
     results/     created automatically
   ```
4. Optional: edit the settings block at the top of `main.m` (`max_size = 2048` downscales larger images so
   they fit in memory; `show_figures = true` also shows input/output side by side).
5. In the Command Window run:
   ```matlab
   main
   ```
   Each image's progress and time is printed. Results are saved as `results/<name>.png`, with the same
   subfolders as `images/` (e.g. `images/custom_dataset/x.jpg` → `results/custom_dataset/x.png`).
   `images/` and `results/` are found next to `main.m`, so it works whatever the current folder is.
6. Right-click `results` → **Download**, and copy the images into `artifact2_haze/dataset_images/c3hlm_results/`.

Notes: inputs can be `.bmp/.png/.jpg/.jpeg/.tif` (any letter case). Non-RGB images are skipped with a warning.
Each image runs k-means with 2000 clusters, so expect several seconds or more per image (longer for 2048 px images).

### USUIR (Python)

Setup (pyenv `ECE253` env, Python 3.12). The PyTorch build supports RTX 50-series GPUs, and the code falls back
to the CPU if no GPU is found:
```bash
pyenv activate ECE253          # or use ~/.pyenv/versions/ECE253/bin/python directly
pip install -r artifact2_haze/USUIR/requirements.txt
```

Enhance a folder of images with each pretrained model. Run from `artifact2_haze/USUIR/`:
```bash
cd artifact2_haze/USUIR

# Model trained on UIEB (diverse real underwater scenes) - paper's main model
python eval.py --data_test ../dataset_images/original \
               --model final_weight/UIEBD_final.pth \
               --output_folder ../dataset_images/usuir_results/uieb_model

# Model trained on RUIE (turbid, green-cast scenes)
python eval.py --data_test ../dataset_images/original \
               --model final_weight/RUIE_final.pth \
               --output_folder ../dataset_images/usuir_results/ruie_model
```

Each output folder contains:
- `J/` - **enhanced images** (compare these with C3HLM)
- `T/` - estimated transmission map (dark = heavy haze)
- `A/` - estimated background light (backscatter veil)

Inputs can be `.png/.jpg/.jpeg/.bmp/.tif` and are processed at full resolution.

PSNR/SSIM against reference images (only for datasets that have references, e.g. UIEB):
```bash
python measure.py --pred_dir ../dataset_images/usuir_results/uieb_model/J \
                  --label_dir <folder of reference images>
```
Outputs and references are matched by file name (the extension may differ).
