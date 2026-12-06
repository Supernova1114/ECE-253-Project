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
  C3HLM/                       MATLAB code (main.m = batch runner)
  USUIR/                       PyTorch code + pretrained weights (final_weight/)
  dataset_images/
    original/                  input images
      custom_bottle_dataset/   26 bottle photos (images/) + ground truth (annotations/) - see "Bottle detection"
      custom_dataset/          other team photos
      other_datasets/          public example hazy underwater images
    c3hlm_results/             C3HLM outputs (same subfolders as original/)
    usuir_results/             USUIR outputs (J/ = enhanced, T/ = transmission, A/ = background light)
    comparison_grid*.png       side-by-side figures (make_comparison_grid.py)
    bottle_box_grid.png        bottle figure with boxes + per-image scores (make_bottle_box_grid.py)
  yolo_runs/                   YOLO evaluation outputs + *_metrics.txt logs
  llm_eval/                    Opus / Gemini prediction scores (evaluate_llm_predictions.py)
  eval_info/                   how the Opus 5.5 and Gemini 4 Neon predictions were made (prompt, time)
  annotation_visualizer.py     browse images with their YOLO boxes
  make_comparison_grid.py      Original / C3HLM / USUIR grid (no boxes)
  make_bottle_box_grid.py      Original / C3HLM / USUIR grid with GT / Opus / Gemini boxes and scores
  box_metrics.py               box matching + precision / recall / F1 / IoU (used by the two scripts below)
  evaluate_llm_predictions.py  dataset-level scores table + bar chart for the Opus / Gemini predictions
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
   subfolders as `images/` (e.g. `images/custom_dataset/x.jpg` → `results/custom_dataset/x.png`).
   `images/` and `results/` are found next to `main.m`, so it works whatever the current folder is.
6. Right-click `results` → **Download**, and copy the images into `artifact2_haze/dataset_images/c3hlm_results/`
   (the bottle results are in `c3hlm_results/custom_bottle_dataset/results/`).

Notes: inputs can be `.bmp/.png/.jpg/.jpeg/.tif` (any letter case). Non-RGB images are skipped with a warning.
Each image runs k-means with 2000 clusters, so expect several seconds or more per image (longer for 2048 px images).

### USUIR (Python)

Setup (pyenv `ECE253` env, Python 3.12). The PyTorch build supports RTX 50-series GPUs, and the code falls back
to the CPU if no GPU is found:
```bash
pyenv activate ECE253          # or use ~/.pyenv/versions/ECE253/bin/python directly
pip install -r artifact2_haze/USUIR/requirements.txt
```

Enhance a folder of images with a pretrained model. Run from `artifact2_haze/USUIR/`:
```bash
cd artifact2_haze/USUIR

# Bottle dataset, model trained on UIEB (diverse real underwater scenes) - the paper's main model
python eval.py --data_test ../dataset_images/original/custom_bottle_dataset/images \
               --model final_weight/UIEBD_final.pth \
               --output_folder ../dataset_images/usuir_results/custom_bottle_dataset

# Alternative model trained on RUIE (turbid, green-cast scenes)
python eval.py --data_test ../dataset_images/original/custom_dataset \
               --model final_weight/RUIE_final.pth \
               --output_folder ../dataset_images/usuir_results/ruie_model
```

Each output folder contains:
- `J/` - **enhanced images** (compare these with C3HLM)
- `T/` - estimated transmission map (dark = heavy haze)
- `A/` - estimated background light (backscatter veil)

Inputs can be `.png/.jpg/.jpeg/.bmp/.tif`. Outputs are always saved as lossless PNG. Same resizing as C3HLM:
`--max_size 2048` (default) downscales larger images so they fit in GPU memory (0 = full resolution), and
`--keep_size` (default on; `--no-keep_size` to disable) resizes outputs back to the original size.

PSNR/SSIM against reference images (only for datasets that have references, e.g. UIEB):
```bash
python measure.py --pred_dir ../dataset_images/usuir_results/uieb_model/J \
                  --label_dir <folder of reference images>
```
Outputs and references are matched by file name (the extension may differ).

## Bottle detection

All commands below run from `artifact2_haze/` with the `ECE253` env (`pip install ultralytics matplotlib pillow`).

### Dataset

`dataset_images/original/custom_bottle_dataset/` - 26 photos (`MICR*.JPG`, 4608×3456) with 87 hand-labeled bottles.

| Folder | Contents |
|---|---|
| `images/` | the photos |
| `annotations/` | **ground truth**, YOLO txt, class 0 = bottle (`classes.txt`) |
| `labels/` | same boxes with COCO class 39 = bottle, for the COCO-pretrained YOLO |
| `opus5.5_predictions/`, `gemini4_neon_predictions/` | boxes found by Claude Opus 5.5 and Gemini 4 Neon (YOLO txt, no confidences); see `eval_info/` |
| `coco_bottle.yaml` | YOLO dataset file |

`c3hlm_results/custom_bottle_dataset/` (enhanced images in `results/`) and `usuir_results/custom_bottle_dataset/`
(enhanced images in `J/`) have the same layout: `images` is a symlink to the enhanced images, `labels` a symlink to
the original labels, and each has its own Opus / Gemini prediction folders (made on the enhanced images). YOLO
resolves symlinked folders to their real name and then can't find `labels/`, so their `coco_bottle.yaml` points at
`val.txt`, a list of `./images/*.png` paths.

### YOLO (COCO-pretrained yolo11x)

```bash
cd dataset_images/original/custom_bottle_dataset      # or c3hlm_results/... / usuir_results/...
yolo val model=~/workspaces/yolo_weights/yolo11x.pt data=coco_bottle.yaml imgsz=1280 batch=4 \
         project=~/workspaces/ECE-253-Project/artifact2_haze/yolo_runs name=original exist_ok=True
```
`project=` is needed, otherwise Ultralytics writes to its global runs folder. Defaults `conf=0.001 iou=0.7`.

| Images | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Original | 0.333 | 0.368 | 0.214 | 0.103 |
| C3HLM | 0.286 | 0.391 | 0.234 | 0.117 |
| USUIR | 0.360 | 0.356 | 0.211 | 0.101 |

### Opus 5.5 / Gemini 4 Neon predictions

```bash
python evaluate_llm_predictions.py            # writes llm_eval/metrics_iou0.5.{csv,md,png}
python evaluate_llm_predictions.py --iou 0.3  # looser match threshold
```
Matching (`box_metrics.py`): class-agnostic, greedy one-to-one by highest IoU, a match needs IoU ≥ 0.5.
Precision = TP / predictions, recall = TP / ground-truth bottles, F1 = their harmonic mean, mean IoU = average IoU of
the matched boxes. The predictions have no confidence scores, so mAP can't be computed.

| Images | Model | P | R | F1 | Mean IoU |
|---|---|---|---|---|---|
| Original | Opus 5.5 | 0.784 | 0.667 | 0.720 | 0.719 |
| Original | Gemini 4 Neon | 0.937 | 0.851 | 0.892 | 0.759 |
| C3HLM | Opus 5.5 | 0.625 | 0.517 | 0.566 | 0.758 |
| C3HLM | Gemini 4 Neon | 0.857 | 0.828 | 0.842 | 0.777 |
| USUIR | Opus 5.5 | 0.744 | 0.667 | 0.703 | 0.721 |
| USUIR | Gemini 4 Neon | 0.906 | 0.885 | 0.895 | 0.797 |

### Figures and viewer

```bash
# Original / C3HLM / USUIR rows with green = ground truth, orange = Opus, light blue = Gemini boxes.
# Under each image: P, R, F1, IoU per model; enhanced rows also show the F1 and IoU change in points vs
# the Original row, e.g. F1_enh - F1_orig (green = better, red = worse; n/a when IoU is undefined because no
# box matched). Source images are never modified. Use a bigger --cell for larger stats text.
python make_bottle_box_grid.py                                       # all 26 -> dataset_images/bottle_box_grid.png
python make_bottle_box_grid.py --images MICR0001 MICR0005 --out picks.png
python make_bottle_box_grid.py --cols 4 --cell 400 --no-stats
python make_bottle_box_grid.py --iou 0.3 --out dataset_images/bottle_box_grid_iou0.3.png  # looser matching

# Plain comparison grid (no boxes)
python make_comparison_grid.py --images MICR0015 MICR0018 haze_1 --groups "Our Dataset:2" "SQUID Dataset:1"

# Browse images with one label folder (Left/Right or a/d, Home/End, q/Esc)
python annotation_visualizer.py \
    --images dataset_images/c3hlm_results/custom_bottle_dataset/results \
    --labels dataset_images/c3hlm_results/custom_bottle_dataset/gemini4_neon_predictions
```
`annotation_visualizer.py` defaults to the original bottle images with the ground truth. Class names come from
`classes.txt` in the labels folder if present, otherwise the class number is shown.
