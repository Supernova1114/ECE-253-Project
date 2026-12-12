# Tools (`tools/*.py`)

Analysis and figure scripts for the bottle-detection evaluation. Run them from the repo root with the `ECE253`
pyenv env (`pip install matplotlib pillow`):

```bash
PYENV_VERSION=ECE253 python tools/<script>.py [options]
```

Whatever the current folder, the scripts read data from and write results to `<repo>/artifact2_haze/`
(`dataset_images/`, `llm_eval/`). Paths you pass yourself (`--src`, `--images`, `--labels`, `--out`) are relative to
the current folder, so the examples below use `artifact2_haze/...`.

| Script | Use case | Output (default) |
|---|---|---|
| `box_metrics.py` | Shared scoring library: matches predicted boxes to ground truth, computes P / R / F1 / mean IoU | – (imported) |
| `evaluate_llm_predictions.py` | Dataset-level scores for every detector × enhancement method | `artifact2_haze/llm_eval/metrics_iou<x>.{csv,md,png}`, `artifact2_haze/llm_eval/f1_iou_<set>_iou<x>.png` |
| `make_best_method_table.py` | Table image: best vs other method per artifact, by F1 change vs Original | `artifact2_haze/llm_eval/best_method_per_artifact_iou<x>.png` |
| `make_bottle_box_grid.py` | Full grids of all 26 bottle photos with GT + predicted boxes and per-image scores | `artifact2_haze/dataset_images/bottle_box_grid_<set>.png` |
| `make_bottle_box_slide.py` | 16:9 slide version of the grid: worst / random / best images | `artifact2_haze/dataset_images/bottle_box_slide_<set>.png` |
| `make_image_grid.py` | Plain grid of photos (no boxes), e.g. the custom-dataset figure | `artifact2_haze/dataset_images/original_bottle_grid.png` |
| `annotation_visualizer.py` | Interactive viewer to check ground-truth or predicted boxes image by image | – (window) |

Dependencies: `evaluate_llm_predictions.py`, `make_bottle_box_grid.py` and `make_bottle_box_slide.py` import
`box_metrics.py`. `make_bottle_box_slide.py` and `make_best_method_table.py` import `make_bottle_box_grid.py`.
`make_best_method_table.py` reads the CSV written by `evaluate_llm_predictions.py`, so run that first.

Typical order to regenerate everything:
```bash
python tools/evaluate_llm_predictions.py && python tools/make_best_method_table.py
python tools/make_bottle_box_grid.py && python tools/make_bottle_box_slide.py && python tools/make_image_grid.py
```

## Expected data layout

All scripts find their data under `<repo>/artifact2_haze/dataset_images/`:

```
dataset_images/
  original/custom_bottle_dataset/
    images/                     26 photos MICR*.JPG
    annotations/                ground truth, YOLO txt (class 0 = bottle) + classes.txt
    opus5.5_predictions/        \
    gemini4_neon_predictions/    > one YOLO txt per image, no confidences
    rf_detr_predictions/        /
  c3hlm_results/custom_bottle_dataset/   results/ (enhanced images) + the 3 prediction folders
  usuir_results/custom_bottle_dataset/   J/ (enhanced images) + the 3 prediction folders
  uiec2_results/, ancuti_results/,
  adaptive_msr_results/, modified_zero_dce_results/   images/ + the 3 prediction folders
```
Images and label files are matched by file name without extension (`MICR0001.JPG` ↔ `MICR0001.png` ↔ `MICR0001.txt`).

Method pairs (`--set`) used by the grid, slide and chart scripts:

| `--set` | Artifact | Rows 2–3 |
|---|---|---|
| `c3hlm_usuir` | 2. Backscattering / haze | C3HLM (classical) / USUIR (learned) |
| `uiec2_ancuti` | 1. Color distortion | UIEC²-Net (learned) / Ancuti fusion (classical) |
| `msr_zerodce` | 3. Nonuniform illumination | Adaptive MSR (classical) / Modified Zero-DCE (learned) |

---

## `box_metrics.py`

Scoring rules shared by all other scripts (not run directly).

- Reads YOLO txt boxes (`class x_center y_center width height`, normalized). Class is ignored (class-agnostic).
- Matching: every GT/prediction pair with IoU ≥ threshold (default `IOU_THRESH = 0.5`) is matched greedily,
  highest IoU first, one-to-one.
- TP = matched predictions, FP = unmatched predictions, FN = unmatched ground-truth boxes.
- Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = harmonic mean, mean IoU = average IoU of the matches.
- A box that overlaps a bottle with IoU < threshold counts as both an FP and an FN.
- The predictions have no confidence scores, so mAP can't be computed.

## `evaluate_llm_predictions.py`

Scores Opus 5.5, Gemini 4 Neon and RF-DETR on the original images and all six enhancement methods (26 images,
92 ground-truth bottles).

```bash
python tools/evaluate_llm_predictions.py              # IoU ≥ 0.5
python tools/evaluate_llm_predictions.py --iou 0.3    # looser matching
```

| Option | Default | Meaning |
|---|---|---|
| `--iou` | 0.5 | IoU needed for a match |
| `--out` | `artifact2_haze/llm_eval/` | output folder |

Outputs:
- `metrics_iou<x>.csv` / `.md`: TP, FP, FN, precision, recall, F1, mean IoU for every method × detector.
- `metrics_iou<x>.png`: small-multiples bar chart of all four metrics.
- `f1_iou_<set>_iou<x>.png`: one chart per method pair, F1 and mean IoU per detector, Original vs the two methods,
  with the change vs Original printed on each bar.

## `make_best_method_table.py`

Table image for the report/slides: for each artifact, the better of its two methods and the F1 change vs Original
for each detector (green = better, red = worse).

```bash
python tools/make_best_method_table.py                # reads artifact2_haze/llm_eval/metrics_iou0.5.csv
python tools/make_best_method_table.py --iou 0.3      # reads artifact2_haze/llm_eval/metrics_iou0.3.csv
```

| Option | Default | Meaning |
|---|---|---|
| `--iou` | 0.5 | which metrics CSV to read |
| `--out` | `artifact2_haze/llm_eval/best_method_per_artifact_iou<x>.png` | output path |

## `make_bottle_box_grid.py`

Full comparison grid of all bottle photos. Row 1 = Original, rows 2–3 = the two methods of a `--set`.

- Box colors: green = ground truth, orange = Opus 5.5, light blue = Gemini 4 Neon, magenta = RF-DETR. Ground truth
  is the same for every row; predictions come from each row's own folder.
- Under each image, one line per detector: P, R, F1, mean IoU. On the enhanced rows, F1 and IoU also show the change
  in points vs the Original row (green = better, red = worse; `n/a` when no box matched).
- Boxes are drawn only on the output; the source images are never modified.

```bash
python tools/make_bottle_box_grid.py                                   # all three sets
python tools/make_bottle_box_grid.py --iou 0.3                         # -> bottle_box_grid_<set>_iou0.3.png
python tools/make_bottle_box_grid.py --set uiec2_ancuti --images MICR0001 MICR0005 --out picks.png
python tools/make_bottle_box_grid.py --cols 4 --cell 400 --no-stats
```

| Option | Default | Meaning |
|---|---|---|
| `--set` | `all` | `c3hlm_usuir`, `uiec2_ancuti`, `msr_zerodce` or `all` |
| `--images` | all 26 | image names without extension |
| `--cols` | 6 | images per block; blocks are stacked vertically |
| `--cell` | 300 | height of each image cell in pixels (bigger = larger text) |
| `--iou` | 0.5 | IoU needed for a match |
| `--no-stats` | off | hide the per-image score lines |
| `--out` | `artifact2_haze/dataset_images/bottle_box_grid_<set>.png` | output path (single `--set` only) |

The full grids are large (≈15 MB PNG each); use the slide version for presentations.

## `make_bottle_box_slide.py`

One 16:9 image per method pair (Google Slides page size), same rows, boxes and score lines as the grid, but only as
many columns as fit (5 at the default size).

Column choice: each image gets a score = average F1 change + average mean-IoU change vs Original, over all three
detectors and both enhanced rows (IoU changes only where a box matched in both rows). The column header shows
both averages.
- Left, "Worst decrease": lowest score.
- Middle, "Random sample": random images from the rest (`--seed`), shown in score order.
- Right, "Best increase": highest score.

```bash
python tools/make_bottle_box_slide.py                                  # all three sets
python tools/make_bottle_box_slide.py --set uiec2_ancuti --seed 3
python tools/make_bottle_box_slide.py --iou 0.3 --rank f1
python tools/make_bottle_box_slide.py --cell 500                       # higher resolution, same layout
```

| Option | Default | Meaning |
|---|---|---|
| `--set` | `all` | method pair |
| `--rank` | `f1+iou` | rank worst/best by `f1+iou`, `f1` or `iou` |
| `--seed` | 0 | random seed for the middle columns |
| `--iou` | 0.5 | IoU needed for a match |
| `--cell` | 300 | image cell height in pixels |
| `--out` | `artifact2_haze/dataset_images/bottle_box_slide_<set>.png` | output path (single `--set` only) |

## `make_image_grid.py`

Plain tiled grid of photos with no labels or boxes, used for the custom-dataset figure.

```bash
python tools/make_image_grid.py                                        # 5 × 2 of the first 10 originals
python tools/make_image_grid.py --images MICR0001 MICR0003 MICR0007 --cols 3 --rows 1
python tools/make_image_grid.py --src artifact2_haze/dataset_images/ancuti_results/images --out ancuti_grid.png
```

| Option | Default | Meaning |
|---|---|---|
| `--src` | `artifact2_haze/dataset_images/original/custom_bottle_dataset/images` | image folder |
| `--images` | first `cols × rows` | image names without extension |
| `--cols`, `--rows` | 5, 2 | grid size |
| `--tile` | 800 | width of each image in pixels (height keeps the aspect ratio) |
| `--gap` | 10 | white space between images in pixels (0 = none) |
| `--out` | `artifact2_haze/dataset_images/original_bottle_grid.png` | output path |

## `annotation_visualizer.py`

Tkinter viewer for checking boxes on a folder of images, e.g. to verify the ground truth or look at one detector's
predictions on one method's images.

```bash
python tools/annotation_visualizer.py                                  # original photos + ground truth
python tools/annotation_visualizer.py \
    --images artifact2_haze/dataset_images/c3hlm_results/custom_bottle_dataset/results \
    --labels artifact2_haze/dataset_images/c3hlm_results/custom_bottle_dataset/gemini4_neon_predictions
```

Keys: Right/Left or d/a = next/previous, Home/End = first/last, q/Esc = quit.

| Option | Default | Meaning |
|---|---|---|
| `--images` | original bottle `images/` | image folder |
| `--labels` | original bottle `annotations/` | YOLO txt folder |
| `--classes` | `classes.txt` in the labels folder | class names (otherwise class numbers are shown) |

---

## Method code (not in this table)

- `C3HLM/` is MATLAB (`main.m` batch runner); see the main `README.md` for running it on MATLAB Online.
- `USUIR/` is the authors' PyTorch code. The two scripts we use, run from `artifact2_haze/USUIR/`:
  - `eval.py`: enhance a folder with a pretrained model (`--data_test`, `--model final_weight/UIEBD_final.pth`,
    `--output_folder`; writes `J/` enhanced, `T/` transmission, `A/` background light).
  - `measure.py`: PSNR/SSIM against reference images (`--pred_dir`, `--label_dir`), only for datasets with references.
