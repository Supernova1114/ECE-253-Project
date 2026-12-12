# Image Enhancement for Improved Underwater Bottle Detection

UCSD ECE 253 final project, team Deep Divers: Cameron Rosenthal, Junwen Gu, Sean Lipps.

We remove three artifacts of underwater photos (color distortion, backscattering/haze, nonuniform illumination),
each with one classical and one learned method, and test whether the enhanced images improve bottle detection on a
dataset we collected. Project proposal: [`documents/project_proposal_revised.pdf`](documents/project_proposal_revised.pdf).

| Artifact | Classical method | Learned method | Code |
|---|---|---|---|
| 1. Color distortion | Ancuti et al. 2018 (color balance + fusion) | UIEC²-Net (Wang et al. 2021) | [`artifact_color_distortion/`](artifact_color_distortion/) |
| 2. Backscattering / haze | C3HLM (Wang et al. 2024) | USUIR (Fu et al. 2022) | [`artifact_haze/`](artifact_haze/README.md) |
| 3. Nonuniform illumination | Adaptive Multi-Scale Retinex (Jobson et al. 1997) | Modified Zero-DCE, Phase 2 H1 (Guo et al. 2020) | [`artifact_nonuniform_illumination/`](artifact_nonuniform_illumination/README.md) |
| Combined | Ancuti → C3HLM → Adaptive MSR or Modified Zero-DCE | | [`artifact_nonuniform_illumination/`](artifact_nonuniform_illumination/README.md) |

## Results

**Dataset.** 26 underwater photographs (4608 × 3456) captured in RAW and JPEG formats near The Marine Room, with 92 manually annotated bottles. The JPEG images are included in this repository.
hand-labeled bottles.

**Detectors.** Every original and enhanced image goes to three detectors (details in [`evaluation/eval_info/`](evaluation/eval_info/)):
- **Claude Opus 5.5** (LLM): views each image with a percent grid, zooms in where needed, writes boxes by hand.
- **Gemini 4 Neon** (LLM): coordinate-gridded previews and 5 parallel annotation agents that box and verify each bottle.
- **RF-DETR Large** (COCO-pretrained detection transformer, confidence ≥ 0.25): about 800 ms per image on a Tesla T4.

Predicted boxes are matched one-to-one to the ground truth, highest IoU first; a match needs IoU ≥ 0.5. We report
precision, recall, F1 and the mean IoU of matched boxes. The LLMs give no confidence scores, so mAP50 is reported
for RF-DETR only.

**F1 per method** (full table with TP/FP/FN, precision, recall and IoU: [`evaluation/llm_eval/metrics_iou0.5.md`](evaluation/llm_eval/metrics_iou0.5.md)):

| Images | Opus 5.5 | Gemini 4 Neon | RF-DETR |
|---|---|---|---|
| Original | 0.711 | 0.865 | 0.375 |
| Ancuti | **0.790** | 0.883 | 0.218 |
| UIEC²-Net | 0.482 | 0.872 | 0.200 |
| C3HLM | 0.549 | 0.818 | 0.380 |
| USUIR | 0.682 | 0.870 | 0.376 |
| Adaptive MSR | 0.765 | 0.886 | **0.430** |
| Modified Zero-DCE | 0.671 | **0.899** | 0.269 |

**RF-DETR mAP50** (from [`artifact_nonuniform_illumination/results/summary/`](artifact_nonuniform_illumination/results/summary/)):

| Images | mAP50 | Recall | F1 | mAP50 change |
|---|---:|---:|---:|---:|
| Original | 0.4128 | 0.2609 | 0.3750 | — |
| Adaptive MSR | **0.4436** | **0.3478** | **0.4295** | **+7.5%** |
| Modified Zero-DCE | 0.2870 | 0.1739 | 0.2689 | −30.5% |
| Ancuti → C3HLM → Adaptive MSR | 0.1458 | 0.0978 | 0.1622 | −64.7% |
| Ancuti → C3HLM → Modified Zero-DCE | 0.2260 | 0.1739 | 0.2388 | −45.3% |

Ancuti performed best among the color correction methods. Neither haze removal method consistently improved detection across all three detectors, although USUIR generally preserved F1 scores better than C3HLM. Adaptive MSR is
the best illumination method and the only one that improves all three detectors. Stacking all three corrections
lowers RF-DETR mAP50 by 45–65%: better-looking images do not necessarily give better detection.

## Repository layout

```
documents/                        project proposal
artifact_color_distortion/        Artifact 1: Ancuti and UIEC²-Net Colab notebooks
artifact_haze/                    Artifact 2: C3HLM (MATLAB) and USUIR (PyTorch) code + README
artifact_nonuniform_illumination/ Artifact 3 + combined pipelines: Adaptive MSR, Zero-DCE training, C3HLM Python/CUDA
                                  port, RF-DETR / YOLO evaluation, checkpoints, logs, results, notebooks + README
detection_results/                   bottle dataset: ground truth + every detector's predictions (original JPGs included, enhanced images excluded)
  original/custom_bottle_dataset/
    images/                       26 original underwater test photos (4608 x 3456 JPG)
    annotations/                  ground truth, YOLO txt, class 0 = bottle (92 boxes)
    opus5.5_predictions/          \
    gemini4_neon_predictions/      > one YOLO txt per image (class ignored when scoring)
    rf_detr_predictions/          /
  c3hlm_results/custom_bottle_dataset/   results/ = enhanced images, + the 3 prediction folders
  usuir_results/custom_bottle_dataset/   J/ = enhanced images, + the 3 prediction folders
  ancuti_results/, uiec2_results/,
  adaptive_msr_results/, modified_zero_dce_results/   images/ = enhanced images, + the 3 prediction folders
evaluation/
  llm_eval/                       score tables (CSV / Markdown) and charts made by tools/
  eval_info/                      how each detector's predictions were made (prompt, strategy, time)
  grid_comparison_graphs/         detection grids used in the report (Figures 6, 8, 10)
tools/                            scoring and figure scripts, documented in tools/TOOLS_README.md
```

The ground truth in `detection_results/original/custom_bottle_dataset/annotations/` is identical to
`artifact_nonuniform_illumination/datasets/annotations_v2/labels/` (the "v2" annotations, 92 bottles). The older v1
annotations (87 bottles) are kept in `artifact_nonuniform_illumination/datasets/annotations/` for the early runs.

## Data

### Original underwater bottle dataset

The repository includes all 26 original underwater photographs
used in the final bottle detection benchmark.

| Property | Details |
|---|---|
| Original images | 26 JPEG photographs |
| Resolution | 4608 × 3456 pixels |
| Ground-truth bottles | 92 (v2 annotations) |
| Annotation format | YOLO bounding boxes |
| Detection class | Bottle |
| Matching threshold | IoU ≥ 0.5 |

- [Original test photographs](detection_results/original/custom_bottle_dataset/images/)
- [Ground-truth annotations](detection_results/original/custom_bottle_dataset/annotations/)
- [COCO-format ground truth](artifact_nonuniform_illumination/datasets/annotations_v2/ground_truth_v2.json)

The photographs retain their original resolution and decoded RGB
pixel values. Camera metadata has been removed before publication.

The original supplementary enhancement experiments used 58
self-collected photographs across two datasets. This release
includes the 26 annotated test images used for the final detection
benchmark. The remaining 32 supplementary images are excluded.

### Evaluation and reproduction

The repository includes the ground-truth annotations, all 21 sets
of detector predictions (7 image sets × 3 detectors), saved
RF-DETR prediction JSONs, trained Zero-DCE checkpoints, and
evaluation results.

Detection scores can be recomputed from the saved predictions
without rerunning GPU inference.

Full-resolution enhanced images are excluded due to storage
requirements. Regenerating detection grids requires the
corresponding enhanced images.

For the illumination enhancement module, use the original images
linked above as the benchmark input directory. Some supplementary
experiment scripts and notebooks retain the original dataset
paths and image-count assumptions (25 and 33 images).

The Artifact 1 notebooks originally use RAW DNG inputs.
Exact reproduction of those RAW-processing experiments requires
the corresponding RAW files, which are not included here.

### External datasets

- **UIEB** (UIEC²-Net training):
  https://li-chongyi.github.io/proj_benchmark.html
- **NUIPUI** (Zero-DCE training):
  https://github.com/Hou-Guojia/NUIPUI

See the [Artifact 3 README](artifact_nonuniform_illumination/README.md)
for detailed training and evaluation instructions.

## Reproducing the results

### 1. Scores and charts (no images or GPU needed)

```bash
pip install matplotlib pillow numpy
python tools/evaluate_llm_predictions.py              # evaluation/llm_eval/metrics_iou0.5.{csv,md,png} + f1_iou_<pair>_iou0.5.png
python tools/evaluate_llm_predictions.py --iou 0.3    # looser matching
python tools/make_best_method_table.py                # evaluation/llm_eval/best_method_per_artifact_iou0.5.png
```
These read only the ground truth and prediction files in `detection_results/`, and reproduce the F1 table above.

RF-DETR single-method and two-stage evaluation results can be recomputed from saved prediction JSONs using cells 17–18 (zero-based indexing) of [Notebook 04](artifact_nonuniform_illumination/notebooks/04_Team_Combined_Pipeline.ipynb). Update the project root path before execution. See section 12 of the [Artifact 3 README](artifact_nonuniform_illumination/README.md) for additional setup instructions.

The final three-stage pipeline results are available in the [combined evaluation summary](artifact_nonuniform_illumination/results/summary/07_combined_two_and_three_stage_v2.csv). Re-running the full three-stage inference pipeline requires the corresponding enhancement inputs and model dependencies.
run cells 17–18 (zero-based indexing) of
[`artifact_nonuniform_illumination/notebooks/04_Team_Combined_Pipeline.ipynb`](artifact_nonuniform_illumination/notebooks/04_Team_Combined_Pipeline.ipynb)
(see section 12 of the [Artifact 3 README](artifact_nonuniform_illumination/README.md)).

### 2. Detection figures (needs the photos and enhanced images, see "Data")

```bash
python tools/make_bottle_box_slide.py     # report Figures 6, 8, 10 -> detection_results/bottle_box_slide_<pair>.png (copies in evaluation/grid_comparison_graphs/)
python tools/make_bottle_box_grid.py      # all 26 images per method pair -> detection_results/bottle_box_grid_<pair>.png
python tools/make_image_grid.py           # dataset figure (Figure 5) -> detection_results/original_bottle_grid.png
python tools/annotation_visualizer.py     # interactive viewer for the ground truth or any prediction folder
```
Options for every script: [`tools/TOOLS_README.md`](tools/TOOLS_README.md).

### 3. Enhanced images (re-running each method)

Put each method's outputs on the 26 bottle photos into the folder shown in the layout above. Enhanced images keep the
original file names (as `.png`) so they are scored against the same ground truth.

| Method | How to run | Output folder (under `detection_results/`) |
|---|---|---|
| Ancuti | Colab: [`artifact_color_distortion/ECE253_Ancuti.ipynb`](artifact_color_distortion/ECE253_Ancuti.ipynb). Reads the RAW `.dng` photos from Google Drive (`underwater_images/our_dataset_2`; change `SRC` / `DST` in the run cell) | `ancuti_results/images/` |
| UIEC²-Net | Colab: [`artifact_color_distortion/ECE253_UIEC2.ipynb`](artifact_color_distortion/ECE253_UIEC2.ipynb). Clones the training code, trains on UIEB (archives in Google Drive `underwater_images/UIEB`), then enhances the RAW photos | `uiec2_results/images/` |
| C3HLM | MATLAB Online, see [`artifact_haze/README.md`](artifact_haze/README.md#c3hlm-on-matlab-online) | `c3hlm_results/custom_bottle_dataset/results/` |
| USUIR | `artifact_haze/USUIR/eval.py`, see [`artifact_haze/README.md`](artifact_haze/README.md#usuir-python) | `usuir_results/custom_bottle_dataset/J/` |
| Adaptive MSR | `artifact_nonuniform_illumination/code/postprocess_adaptive_msr.py --input-dir <photos> --output-dir <out>`, see section 13 of the [Artifact 3 README](artifact_nonuniform_illumination/README.md) | `adaptive_msr_results/images/` |
| Modified Zero-DCE | Notebook `02_Bottle_Detection_Evaluation.ipynb` with `checkpoints/exp_H1/best.pth` (to retrain: notebook `01` or `code/train.py --config configs/exp_H1.yaml`), see the [Artifact 3 README](artifact_nonuniform_illumination/README.md) | `modified_zero_dce_results/images/` |
| Combined pipelines | Notebook `04_Team_Combined_Pipeline.ipynb` (C3HLM via `code/c3hlm_py/`) | `artifact_nonuniform_illumination/results/` |

### 4. Detections

- **Opus 5.5 / Gemini 4 Neon:** give the model the prompt in [`evaluation/eval_info/claude_opus5.5.txt`](evaluation/eval_info/claude_opus5.5.txt),
  pointing it at one method's image folder and that method's `opus5.5_predictions/` or `gemini4_neon_predictions/`
  folder. Each run writes one YOLO txt per image. LLM output varies between runs, so re-running gives slightly
  different boxes; the predictions used in the report are the ones in git.
- **RF-DETR Large:** notebook `04_Team_Combined_Pipeline.ipynb` (`rfdetr==1.13.0`). The `rf_detr_predictions/`
  folders hold its detections with confidence ≥ 0.25 as YOLO txt.

Then go back to step 1 to score them.
