# ECE-253-Project

Underwater photo artifact removal (color distortion, backscattering/haze, nonuniform illumination), with the goal
of testing whether removing these artifacts improves underwater bottle detection.

Team Deep Divers: Cameron Rosenthal, Junwen Gu, Sean Lipps. Final report: `final_report.pdf`
(`final_report_revised.pdf` = corrected Artifact 2 text, changes highlighted). Proposal: `ECE 253 Project Proposal Revised.pdf`.

| Artifact | Classical method | Learned method |
|---|---|---|
| 1. Color distortion | Ancuti et al. 2018, color balance + fusion | UIEC²-Net (Wang et al. 2021) |
| 2. Backscattering / haze | C3HLM (Wang et al. 2024) | USUIR (Fu et al. 2022) |
| 3. Nonuniform illumination | Adaptive Multi-Scale Retinex (Jobson et al. 1997) | Modified Zero-DCE (Guo et al. 2020) |

This repository organizes the enhancement methods and shared bottle-detection evaluation into separate modules:

- [Artifact 1: Color Distortion](artifact_color_distortion/)
- [Artifact 2: Backscattering / Haze](artifact_haze/)
- [Artifact 3: Nonuniform Illumination and Combined Enhancement](artifact_nonuniform_illumination/)
- [Shared Evaluation Tools](tools/)

Detectors, each run on the original and every enhanced version of the 26 bottle photos (details in `artifact2_haze/eval_info/`):
- **Claude Opus 5.5** (LLM): views each image with a percent grid, zooms in where needed, writes boxes by hand.
- **Gemini 4 Neon** (LLM): coordinate-gridded previews, 5 parallel annotation agents that box and verify each bottle.
- **RF-DETR Large** (detection transformer, COCO-pretrained): ~800 ms per image on a Tesla T4.

Main result (IoU ≥ 0.5, F1 change vs Original; `artifact2_haze/llm_eval/best_method_per_artifact_iou0.5.png`):
Ancuti is best for color, USUIR for haze (least harmful; neither haze method clearly helps), and Adaptive MSR for lighting
(the only method that improves all three detectors).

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
    usuir_results/             USUIR outputs (J/ = enhanced, T/ = transmission, A/ = background light);
                               uieb_model/ = UIEB-model run on the 16 other_datasets images
    uiec2_results/             Artifact 1, learned  (images/ + prediction folders, bottle photos only)
    ancuti_results/            Artifact 1, classical
    adaptive_msr_results/      Artifact 3, classical
    modified_zero_dce_results/ Artifact 3, learned
    bottle_box_grid_<set>.png  bottle figures with boxes + per-image scores (make_bottle_box_grid.py)
    bottle_box_slide_<set>.png 16:9 slide version: worst / random / best images (make_bottle_box_slide.py)
    original_bottle_grid.png   plain grid of the original bottle photos (make_image_grid.py)
  yolo_runs/                   old YOLO evaluation outputs + *_metrics.txt logs (see "YOLO" below)
  llm_eval/                    Opus / Gemini / RF-DETR scores, charts and best-method table
  eval_info/                   how each detector's predictions were made (prompt / strategy, time)

tools/                         analysis + figure scripts (see tools/TOOLS_README.md)
  box_metrics.py               box matching + precision / recall / F1 / IoU (imported by the scripts below)
  evaluate_llm_predictions.py  dataset-level scores table + bar charts for all detectors and methods
  make_best_method_table.py    table image: best vs other method per artifact (F1 change vs Original)
  make_bottle_box_grid.py      Original vs two methods per grid, with GT / Opus / Gemini / RF-DETR boxes and scores
  make_bottle_box_slide.py     same, as one 16:9 slide per method pair: worst / random / best images
  make_image_grid.py           plain image grid (no labels, no boxes)
  annotation_visualizer.py     browse images with their YOLO boxes
  TOOLS_README.md              use case, options and outputs of every script
```

Every `<method>_results/` folder used for detection has the same prediction folders as
`original/custom_bottle_dataset/`: `opus5.5_predictions/`, `gemini4_neon_predictions/`, `rf_detr_predictions/`
(YOLO txt, one file per image, made on that method's enhanced images).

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

## Artifact 3: Nonuniform Illumination

| Method | Type | Reference |
|---|---|---|
| Adaptive Multi-Scale Retinex (MSR) | Classical | Jobson et al., IEEE TIP, 1997 |
| Modified Zero-DCE (Phase 2 H1) | Learned | Guo et al., CVPR, 2020 |

### Adaptive Multi-Scale Retinex

Adaptive MSR estimates local illumination through multi-scale Gaussian filtering and
adjusts enhancement strength spatially. Dark regions receive stronger correction,
while well-illuminated regions undergo limited brightness adjustment.

The implementation includes the original spatial-domain algorithm and accelerated
Pyramid and FFT implementations for high-resolution underwater images.

### Modified Zero-DCE

The modified Zero-DCE model estimates pixel-wise enhancement curves using a
lightweight convolutional neural network. The final Phase 2 H1 configuration reduces
the exposure target from 0.60 to 0.40 and replaces the original color constancy
loss with an input-relative chromaticity preservation loss.

Training and validation use the NUIPUI dataset with a fixed split of 960 training,
120 validation, and 120 test image pairs.

### Implementation and reproduction

The [Artifact 3 module](artifact_nonuniform_illumination/README.md) contains
the full environment setup, training instructions, dataset preparation,
benchmark results, and reproduction commands.

| Directory | Contents |
|---|---|
| [code](artifact_nonuniform_illumination/code/) | Enhancement algorithms, training, inference, and evaluation |
| [checkpoints](artifact_nonuniform_illumination/checkpoints/) | Trained Zero-DCE model checkpoints |
| [notebooks](artifact_nonuniform_illumination/notebooks/) | Four Google Colab experiment notebooks |
| [datasets](artifact_nonuniform_illumination/datasets/) | Legacy and final bottle annotations |
| [results](artifact_nonuniform_illumination/results/) | Saved predictions and quantitative evaluation results |
| [figures](artifact_nonuniform_illumination/figures/) | Qualitative and quantitative comparisons |
| [splits](artifact_nonuniform_illumination/splits/) | Reproducible NUIPUI dataset splits |
| [logs](artifact_nonuniform_illumination/logs/) | Training configurations and histories |

## Combined Enhancement Pipelines

We evaluated two three-stage pipelines to investigate the cumulative effect of
correcting color distortion, haze, and nonuniform illumination.

1. Ancuti → C3HLM → Adaptive MSR
2. Ancuti → C3HLM → Modified Zero-DCE (Phase 2 H1)

### RF-DETR Large detection results

All results below use the final v2 annotations, containing 92 bottles across
26 underwater photographs. Detection matching uses an IoU threshold of 0.5.

| Method | mAP50 | Recall | F1 | Relative mAP50 change |
|---|---:|---:|---:|---:|
| Original | 0.4128 | 0.2609 | 0.3750 | — |
| Adaptive MSR | **0.4436** | **0.3478** | **0.4295** | **+7.5%** |
| Modified Zero-DCE | 0.2870 | 0.1739 | 0.2689 | −30.5% |
| Ancuti → C3HLM → Adaptive MSR | 0.1458 | 0.0978 | 0.1622 | −64.7% |
| Ancuti → C3HLM → Modified Zero-DCE | 0.2260 | 0.1739 | 0.2388 | −45.3% |

Adaptive MSR improved detection when applied individually, increasing the number
of true positives from 24 to 32. Both three-stage pipelines reduced detection
performance, suggesting that successive enhancement operations may suppress
features useful for object detection.

Detailed results are available in the following files:

- [RF-DETR evaluation across all methods](artifact_nonuniform_illumination/results/summary/04_rfdetr_v2_all_methods.csv)
- [Two-stage and three-stage pipeline comparisons](artifact_nonuniform_illumination/results/summary/07_combined_two_and_three_stage_v2.csv)
- [Final ground-truth annotations](artifact_nonuniform_illumination/datasets/annotations_v2/ground_truth_v2.json)

## Bottle detection

Every analysis script (use case, options, outputs, data layout) is documented in
[`tools/TOOLS_README.md`](tools/TOOLS_README.md).

The scripts are in `tools/`. Run them from the repo root with the `ECE253` env
(`pip install matplotlib pillow`, plus `ultralytics` for the old YOLO runs). They always read data from and write
results to `artifact2_haze/` (`dataset_images/`, `llm_eval/`); folder paths below are relative to `artifact2_haze/`
unless they start with `artifact2_haze/`.
```bash
PYENV_VERSION=ECE253 python tools/evaluate_llm_predictions.py
```

### Dataset

`dataset_images/original/custom_bottle_dataset/` - 26 photos (`MICR*.JPG`, 4608×3456) taken while snorkeling by
The Marine Room, with 92 hand-labeled bottles (from the Ultralytics export `annotations/xenodochial-lynx.ndjson`).

| Folder | Contents |
|---|---|
| `images/` | the photos |
| `annotations/` | **ground truth**, YOLO txt, class 0 = bottle (`classes.txt`) |
| `opus5.5_predictions/`, `gemini4_neon_predictions/`, `rf_detr_predictions/` | boxes found by each detector (YOLO txt, no confidences); see `eval_info/` |

Enhanced images: `c3hlm_results/custom_bottle_dataset/results/`, `usuir_results/custom_bottle_dataset/J/`, and
`images/` in each of the Artifact 1 / 3 folders. Enhanced images keep the original file names (as `.png`), so they
are scored against the same `annotations/`.

### YOLO (COCO-pretrained yolo11x) - superseded

Early baseline, replaced by RF-DETR. These numbers used an earlier 87-box version of the ground truth (now 92), and
the YOLO-format `labels/` (COCO class 39 = bottle) and `original/.../coco_bottle.yaml` have since been removed, so the
`labels` symlinks in `c3hlm_results/` and `usuir_results/custom_bottle_dataset/` are broken. To rerun, regenerate
`labels/` from `annotations/` with the class changed from 0 to 39, plus a `coco_bottle.yaml`, then:

```bash
cd dataset_images/original/custom_bottle_dataset      # or c3hlm_results/... / usuir_results/...
yolo val model=~/workspaces/yolo_weights/yolo11x.pt data=coco_bottle.yaml imgsz=1280 batch=4 \
         project=~/workspaces/ECE-253-Project/artifact2_haze/yolo_runs name=original exist_ok=True
```
`project=` is needed, otherwise Ultralytics writes to its global runs folder. Defaults `conf=0.001 iou=0.7`.
The enhanced-image folders use `val.txt` (a list of `./images/*.png`) because YOLO resolves the symlinked `images/`
to its real name and then can't find `labels/`.

| Images (87 GT boxes) | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Original | 0.333 | 0.368 | 0.214 | 0.103 |
| C3HLM | 0.286 | 0.391 | 0.234 | 0.117 |
| USUIR | 0.360 | 0.356 | 0.211 | 0.101 |

### Opus 5.5 / Gemini 4 Neon / RF-DETR predictions (all enhancement methods)

```bash
python tools/evaluate_llm_predictions.py            # writes llm_eval/metrics_iou0.5.{csv,md,png}
                                              # + llm_eval/f1_iou_<set>_iou0.5.png: F1 & IoU per model, Original vs each method pair
python tools/evaluate_llm_predictions.py --iou 0.3  # looser match threshold
python tools/make_best_method_table.py              # best vs other method per artifact -> llm_eval/best_method_per_artifact_iou0.5.png
                                              # (reads metrics_iou0.5.csv; --iou 0.3 for the other one)
```
Matching (`box_metrics.py`): class-agnostic, greedy one-to-one by highest IoU, a match needs IoU ≥ 0.5.
Precision = TP / predictions, recall = TP / ground-truth bottles, F1 = their harmonic mean, mean IoU = average IoU of
the matched boxes. The shared YOLO-format TXT predictions omit confidence scores, so mAP cannot be computed from these files. The Artifact 3 module separately retains confidence-scored RF-DETR JSON predictions for mAP evaluation.

IoU ≥ 0.5, 26 images, 92 ground-truth bottles (IoU ≥ 0.3 version in `llm_eval/metrics_iou0.3.md`):

| Images | Model | TP | FP | FN | Precision | Recall | F1 | Mean IoU |
|---|---|---|---|---|---|---|---|---|
| Original | Opus 5.5 | 59 | 15 | 33 | 0.797 | 0.641 | 0.711 | 0.716 |
| Original | Gemini 4 Neon | 74 | 5 | 18 | 0.937 | 0.804 | 0.865 | 0.759 |
| Original | RF-DETR | 24 | 12 | 68 | 0.667 | 0.261 | 0.375 | 0.777 |
| C3HLM | Opus 5.5 | 45 | 27 | 47 | 0.625 | 0.489 | 0.549 | 0.758 |
| C3HLM | Gemini 4 Neon | 72 | 12 | 20 | 0.857 | 0.783 | 0.818 | 0.777 |
| C3HLM | RF-DETR | 26 | 19 | 66 | 0.578 | 0.283 | 0.380 | 0.835 |
| USUIR | Opus 5.5 | 58 | 20 | 34 | 0.744 | 0.630 | 0.682 | 0.723 |
| USUIR | Gemini 4 Neon | 77 | 8 | 15 | 0.906 | 0.837 | 0.870 | 0.797 |
| USUIR | RF-DETR | 25 | 16 | 67 | 0.610 | 0.272 | 0.376 | 0.800 |
| UIEC2-Net | Opus 5.5 | 41 | 37 | 51 | 0.526 | 0.446 | 0.482 | 0.741 |
| UIEC2-Net | Gemini 4 Neon | 78 | 9 | 14 | 0.897 | 0.848 | 0.872 | 0.815 |
| UIEC2-Net | RF-DETR | 12 | 16 | 80 | 0.429 | 0.130 | 0.200 | 0.756 |
| Ancuti | Opus 5.5 | 66 | 9 | 26 | 0.880 | 0.717 | 0.790 | 0.771 |
| Ancuti | Gemini 4 Neon | 79 | 8 | 13 | 0.908 | 0.859 | 0.883 | 0.806 |
| Ancuti | RF-DETR | 13 | 14 | 79 | 0.481 | 0.141 | 0.218 | 0.795 |
| Adaptive MSR | Opus 5.5 | 65 | 13 | 27 | 0.833 | 0.707 | 0.765 | 0.763 |
| Adaptive MSR | Gemini 4 Neon | 78 | 6 | 14 | 0.929 | 0.848 | 0.886 | 0.829 |
| Adaptive MSR | RF-DETR | 32 | 25 | 60 | 0.561 | 0.348 | 0.430 | 0.780 |
| Mod. Zero-DCE | Opus 5.5 | 56 | 19 | 36 | 0.747 | 0.609 | 0.671 | 0.708 |
| Mod. Zero-DCE | Gemini 4 Neon | 80 | 6 | 12 | 0.930 | 0.870 | 0.899 | 0.807 |
| Mod. Zero-DCE | RF-DETR | 16 | 11 | 76 | 0.593 | 0.174 | 0.269 | 0.785 |

### Figures and viewer

```bash
# Original + two enhanced rows; green = ground truth, orange = Opus, light blue = Gemini, magenta = RF-DETR boxes.
# Under each image: P, R, F1, IoU per model; enhanced rows also show the F1 and IoU change in points vs
# the Original row, e.g. F1_enh - F1_orig (green = better, red = worse; n/a when IoU is undefined because no
# box matched). Source images are never modified. Use a bigger --cell for larger stats text.
# Three grids (--set): c3hlm_usuir (C3HLM / USUIR), uiec2_ancuti (UIEC2-Net / Ancuti fusion),
# msr_zerodce (Adaptive MSR / Modified Zero-DCE); images + predictions from each <method>_results/ folder.
python tools/make_bottle_box_grid.py                                       # all three -> dataset_images/bottle_box_grid_<set>.png
python tools/make_bottle_box_grid.py --set uiec2_ancuti --images MICR0001 MICR0005 --out picks.png
python tools/make_bottle_box_grid.py --cols 4 --cell 400 --no-stats
python tools/make_bottle_box_grid.py --iou 0.3                             # looser matching -> bottle_box_grid_<set>_iou0.3.png

# Slide version (16:9, as many columns as fit, 5 at the default size). Columns are ranked by a combined score:
# avg ΔF1 + avg ΔIoU vs Original (all 3 models, both enhanced rows). Left = "Worst decrease" (lowest),
# right = "Best increase" (highest), middle = random sample (--seed). --rank f1 or --rank iou ranks by one metric.
python tools/make_bottle_box_slide.py                                      # -> dataset_images/bottle_box_slide_<set>.png
python tools/make_bottle_box_slide.py --set uiec2_ancuti --seed 3 --rank f1

# Plain image grid of the original bottle photos (no labels, no boxes)
python tools/make_image_grid.py                                            # 5 x 2 of the first 10 -> dataset_images/original_bottle_grid.png
python tools/make_image_grid.py --images MICR0001 MICR0003 MICR0007 --cols 3 --rows 1 --tile 800 --gap 10

# Browse images with one label folder (Left/Right or a/d, Home/End, q/Esc)
python tools/annotation_visualizer.py \
    --images artifact2_haze/dataset_images/c3hlm_results/custom_bottle_dataset/results \
    --labels artifact2_haze/dataset_images/c3hlm_results/custom_bottle_dataset/gemini4_neon_predictions
```
`annotation_visualizer.py` defaults to the original bottle images with the ground truth. Class names come from
`classes.txt` in the labels folder if present, otherwise the class number is shown.
