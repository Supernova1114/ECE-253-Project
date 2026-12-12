# Unified Zero-DCE comparison

`compare_methods.py` evaluates fixed checkpoints and produces comparison figures.
It does not train, modify model architecture, change configuration files, generate
splits, or select checkpoints using test data. Only this script and this README
are new; existing source files and previous experiment outputs remain unchanged.

The reported training results in the project brief are **validation results**.
No validation PSNR/SSIM numbers are hardcoded as test results. Quantitative test
results are computed from actual model outputs and the existing 120 test pairs.
Experiment D is treated as already selected using validation data.

## Six distinct methods

| Display name | Source | Output subdirectory |
| --- | --- | --- |
| Original Input | Unmodified preprocessed image | `original_input` |
| MSR | Existing `baselines.msr` | `msr` |
| Adaptive MSR | Existing `baselines.adaptive_msr` | `adaptive_msr` |
| Official Pretrained Zero-DCE | `checkpoints/official/Epoch99.pth` | `official_pretrained` |
| Original Zero-DCE (Scratch) | `checkpoints/zero_dce_scratch_seed42_l4/best.pth` | `original_scratch` |
| Modified Zero-DCE (Scratch) | `checkpoints/exp_D/best.pth` | `modified_scratch` |

All neural methods use the existing 79,416-parameter architecture. By default `--modified-checkpoint` uses Phase 1 `checkpoints/exp_D/best.pth`, and `--modified-objective {auto,phase1_D,phase2_H1}` (default `auto`) also natively supports Phase 2 `checkpoints/exp_H1/best.pth` (`color=0.0, chroma=1.0`). For the two
independently trained models the script requires:

- Strict state-dictionary compatibility and finite parameters, using `load_model`.
- Recorded `initialization.mode == scratch` and no pretrained initialization path.
- A `split_digest` matching all existing master-manifest records.
- Actual saved objective configuration: original E=0.6/color=5, modified
  E=0.4/color=1; both spatial=1, exposure=10, smoothness=200, exposure patch=16.
- No smoke checkpoint in a formal run.

Metadata records the actual checkpoint epoch, complete configuration, provenance,
SHA256 digest and split hash. It does not assume the original best epoch is 1 or
the modified best epoch is 60 merely because those were reported in the brief.

The official checkpoint is optional at its default location. If absent, the
script prints an omission message, records the omission in metadata, and produces
five-method results and six-column NUIPUI panels. It never substitutes random
weights. An explicitly supplied but nonexistent official path is an error. The
official input must be a compatible raw state dictionary; local training
checkpoint wrappers are rejected. Compatibility and a recorded hash do not prove
where a raw file came from: obtain it from the original authors.

## Colab setup

Upload `compare_methods.py` and this README into the existing Drive `code` folder.
Keep the existing Python modules and `config.yaml` alongside them. In Colab,
mount Drive in a Python cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Install the project's existing requirements:

```python
%cd /content/drive/MyDrive/ECE253_Project/code
%pip install -r requirements.txt
import torch
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
```

For SSD reads, use this shell cell if the datasets have not already been copied:

```bash
%%bash
mkdir -p /content/ECE253_data/datasets
cp -a /content/drive/MyDrive/ECE253_Project/datasets/NUIPUI /content/ECE253_data/datasets/
cp -a /content/drive/MyDrive/ECE253_Project/datasets/our_dataset /content/ECE253_data/datasets/
cp -a /content/drive/MyDrive/ECE253_Project/datasets/our_dataset_2 /content/ECE253_data/datasets/
```

`--dataset-root` points to the directory containing `NUIPUI`, `our_dataset` and
`our_dataset_2`. Omit it to read `project-root/datasets` directly. Checkpoints,
split manifests and logs always come from `--project-root`; new comparison
outputs also remain there, on Drive. The script reads all four existing split
CSVs and verifies their agreement without creating or changing any manifest.
Only the selected evaluation partition's image pixels are loaded.

### Place the official weights

Obtain the original `Epoch99.pth` linked/provided in the
[official Zero-DCE repository](https://github.com/Li-Chongyi/Zero-DCE), and upload
it to `MyDrive/Downloads/Epoch99.pth`. Then copy it without replacing an existing
official weight file:

```bash
%%bash
mkdir -p /content/drive/MyDrive/ECE253_Project/checkpoints/official
cp -n /content/drive/MyDrive/Downloads/Epoch99.pth \
  /content/drive/MyDrive/ECE253_Project/checkpoints/official/Epoch99.pth
ls -lh /content/drive/MyDrive/ECE253_Project/checkpoints/official/Epoch99.pth
```

If you uploaded it somewhere else, either adjust the copy source or pass
`--official-weights /absolute/path/to/Epoch99.pth`. The comparison script does
not download or overwrite weights.

## Smoke test before formal evaluation

```bash
%%bash
cd /content/drive/MyDrive/ECE253_Project/code
python compare_methods.py \
  --project-root /content/drive/MyDrive/ECE253_Project \
  --dataset-root /content/ECE253_data/datasets \
  --device cuda \
  --output-name final_comparison \
  --smoke-test
```

This uses the lowest numeric **validation** ID from each LD category (six images)
and the first two lexicographically sorted independent images per dataset. It
does not load held-out test images. It reads full existing validation histories
for the ablation figures. Output is automatically separated under
`results/final_comparison_smoke/`, with `smoke_only: true` in metadata. Quantitative
figures are labeled `VALIDATION SMOKE`; their values are not test results.

Smoke mode still loads and verifies the supplied checkpoints; it does not
silently invent synthetic weights. Synthetic checkpoints were used only in the
local software verification described below. Use `--device cpu --image-size 32`
for a lightweight smoke run if appropriate; the formal default remains 256.

## Full comparison on Colab

```bash
%%bash
cd /content/drive/MyDrive/ECE253_Project/code
python compare_methods.py \
  --project-root /content/drive/MyDrive/ECE253_Project \
  --dataset-root /content/ECE253_data/datasets \
  --device cuda \
  --output-name final_comparison
```

This evaluates exactly the 120 rows of `splits/NUIPUI_test.csv`, processes all
25+33 independent images, and generates the ablation figures. There is no test
subset option in formal mode and no checkpoint search. The same image set and
preprocessing are used for every available method.

All paths can be explicit, for example:

```bash
%%bash
cd /content/drive/MyDrive/ECE253_Project/code
python compare_methods.py \
  --project-root /content/drive/MyDrive/ECE253_Project \
  --dataset-root /content/ECE253_data/datasets \
  --original-checkpoint /content/drive/MyDrive/ECE253_Project/checkpoints/zero_dce_scratch_seed42_l4/best.pth \
  --modified-checkpoint /content/drive/MyDrive/ECE253_Project/checkpoints/exp_D/best.pth \
  --official-weights /content/drive/MyDrive/ECE253_Project/checkpoints/official/Epoch99.pth \
  --device cuda --image-size 256 --output-name final_comparison_all_six

# Evaluate Phase 2 H1 (chromaticity preservation objective) directly:
python compare_methods.py \
  --project-root /path/to/ECE253_Project \
  --dataset-root /path/to/datasets \
  --modified-checkpoint /path/to/ECE253_Project/checkpoints/exp_H1/best.pth \
  --modified-objective phase2_H1 \
  --device cuda --image-size 256 --output-name final_comparison_phase2_H1_v2
```

Use absolute paths for overrides. The ablation log names remain the five specified
experiment names, so checkpoint overrides should still represent those same
experiments. Saved configurations are checked against the stated objectives.

### Optional stages and resolution

- `--skip-independent`: paired NUIPUI evaluation and ablation only.
- `--skip-quantitative`: independent inference and ablation only; no NUIPUI
  output images or test metrics are generated.
- `--skip-ablation`: skip log-dependent figures, for example while debugging
  checkpoint/image loading. Otherwise all five histories are required.
- `--native-resolution`: native dimensions for independent images only. NUIPUI
  quantitative resolution remains `--image-size`, default 256. Every method
  receives the same dimensions for each image. No automatic tiling/downscaling
  occurs; large native images may exceed available GPU memory.
- `--image-size N`: set a common square size (at least 7) for quantitative and
  non-native independent processing. Report any nondefault resolution; baseline
  Gaussian scales remain measured in pixels at that resolution.
- `--device cpu`, `cuda`, or `auto`: device selection. CUDA requests fail if CUDA
  is unavailable; `auto` chooses CUDA if available, otherwise CPU.

Example for native independent comparisons in a separate output directory:

```bash
%%bash
cd /content/drive/MyDrive/ECE253_Project/code
python compare_methods.py \
  --project-root /content/drive/MyDrive/ECE253_Project \
  --dataset-root /content/ECE253_data/datasets \
  --device cuda --output-name independent_native \
  --native-resolution --skip-quantitative --skip-ablation
```

## Metrics and timing conventions

The script imports the existing EXIF-aware RGB loader, bilinear resizing,
normalized float32 conversion, Retinex baselines, checkpoint loading, metrics,
population-statistics aggregation and PNG rendering. Neither the model nor the
baseline definitions are reimplemented. `inference.py` was inspected for its
directory and naming conventions; its single-model entry point is not invoked.
`ensure_splits` is deliberately not called because it can write missing CSVs.

Default inputs/references are 256×256 encoded RGB values in [0,1]. Metrics are
calculated before 8-bit PNG quantization: RGB PSNR with `data_range=1.0`, and
RGB-averaged SSIM with `data_range=1.0`, a 7×7 uniform window and sample covariance.
There is no border cropping, Y-channel substitution or reference-based fitting.
Reported mean and standard deviation use per-image metrics, with population
standard deviation (`ddof=0`), across 120 images overall or 20 per LD category.

`quantitative/improvements.csv` gives **absolute differences**, modified minus
each other method, for overall and per-category means. PSNR differences are in
dB; SSIM differences are in SSIM units, not percentages. Negative differences
are retained. Exact reference matches yield infinite PSNR; undefined PSNR
dispersion and `inf-inf` differences are empty cells, not fabricated finite values.

Latency uses batch size one and float32 inference. Each new image shape gets
three warmup forwards per neural model and one warmup call per Retinex method.
GPU timing synchronizes before and after each timed call. Measurements include
array/tensor conversion, transfers and output conversion, but exclude warmup,
image decoding, resizing, metrics, file saving and plotting. Retinex runs on CPU;
networks run on the selected device. Original Input measures an identity copy.
These are single-observation per-image deployment latencies, not repeated
microbenchmarks or hardware-normalized CPU/GPU speed comparisons. Metadata and
the recorded environment identify device and software settings.

## Ablation study

The script reads the five existing `logs/<run>/history.csv` files for
`zero_dce_scratch_seed42_l4`, `exp_A`, `exp_B`, `exp_C`, and `exp_D`. Epochs must
be contiguous from 1, with at least 20 per experiment and at least 60 for D.
Missing/invalid logs fail explicitly; they are not replaced with the numbers
from the project brief. `--skip-ablation` allows the other stages to proceed.

Outputs include:

- Validation PSNR and SSIM curves restricted to epochs 1–20 for all five runs.
- Best validation PSNR within those same first 20 epochs for an equal-budget
  comparison, plus the corresponding SSIM and selected epoch.
- A separate best-validation chart across each complete recorded run, clearly
  labeled as unequal training budgets and annotated with actual epoch counts.
- Original versus Modified validation convergence using their full histories;
  these plots are explicitly labeled as unequal budgets.
- D's validation PSNR/SSIM curves through epoch 60, and a separate JSON summary
  of its first-20 best, first-60 best, epoch-60 metrics and PSNR difference.
- Exposure/color-weight table with first-20 results. Other weights remain fixed.

Every best-epoch selection uses **validation PSNR**, with earliest epoch winning
ties; accompanying SSIM comes from that epoch, not a separately chosen SSIM peak.
Absolute training losses with different definitions are not compared as quality.

The original and D checkpoint configurations are always verified. Available
`logs/<run>/config.yaml` files are also checked. If A/B/C saved configs are absent,
their exposure/color settings are explicitly labeled as the user-specified
design rather than claimed to be checkpoint-verified. Actual validation metrics
still come exclusively from their CSV logs. Configuration sources and source
file hashes are saved for review.

## Output organization and figure data

```text
results/final_comparison/
├── quantitative/
│   ├── per_image.csv
│   ├── overall.csv
│   ├── per_category.csv
│   └── improvements.csv
├── nuipui/
│   ├── enhanced/<method>/<LD category>/<image ID>.png
│   ├── references/<LD category>/<example ID>.png
│   └── comparisons/                    # Six deterministic example panels + CSVs
├── independent/
│   ├── our_dataset/enhanced/<method>/...
│   ├── our_dataset/comparisons/...
│   ├── our_dataset_2/enhanced/<method>/...
│   ├── our_dataset_2/comparisons/...
│   └── inference_times.csv
├── ablation/                          # Validation figures, CSVs, D summary, hashes
├── figures/                           # Presentation copies and matching CSVs
├── metadata.json
├── environment.json
└── requirements-frozen.txt
```

All figures are 300 DPI PNGs. Overall PSNR/SSIM and per-LD PSNR/SSIM each have
their own figure. NUIPUI examples use the lowest numeric ID in each category,
chosen without looking at metrics. With official weights, their seven columns
show all six methods plus the reference, with image ID, category and per-image
PSNR/SSIM. Independent panels cover every image; the first three lexicographic
filenames per dataset are copied to `figures/` as representative examples.

Every figure has a same-stem CSV. For charts/tables this contains the numerical
data plotted. Image-panel CSVs identify the exact saved RGB PNG pixel sources
and include metrics or timing/size data as appropriate. Pixel-source paths are
relative to the comparison root (`path_base=comparison_root`), so they still
resolve after downloading or archiving the entire output directory. Panels are rendered
from those saved PNGs, making their image content reproducible; metric labels
still describe the pre-quantization outputs. The two independent trees preserve
relative paths and append `.png` after the original extension to avoid filename
collisions. **No independent PSNR/SSIM is computed or reported.**

Metadata records completed/skipped stages and either `complete` or `failed`.
An interrupted/incomplete comparison must not be reported as a completed result.

## Protecting existing work

A nonempty output directory is refused by default. Choose a new output name
for another run. With `--overwrite`, only a directory already identified by its
metadata as belonging to `compare_methods.py` can be replaced. It is first
renamed to a timestamped `.backup_...` sibling, preserving the prior comparison.
Existing experiment directories and symlinked output directories are rejected;
older experiment results without this script's ownership marker are protected
even if `--overwrite` is supplied. No logs, weights or split files are written.

## Local verification and remaining work

Local checks use synthetic RGB images, synthetic state dictionaries and synthetic
validation histories in a temporary project, never the actual held-out test data.
The script compiles and imports against the existing module signatures. CPU
checks cover six distinct methods, strict checkpoint loading, objective and split
validation, reference metrics, missing official weights, output organization,
PNG/CSV figures, overwrite protection and native independent inference.

The smoke integration processes six synthetic validation pairs and two images
from each independent set through all six methods. A separate synthetic check
processes all 25+33 native images; redundant figure rendering is replaced in
that count check, while actual 300 DPI rendering is exercised by the smoke run.
No held-out test image files are even created in the fixture. Synthetic numbers
are not performance results and no synthetic weights are included in this project.

Compile and inspect the CLI locally with:

```bash
cd <REPO_ROOT>/code
.venv/bin/python -m py_compile compare_methods.py
.venv/bin/python compare_methods.py --help
```

Actual Drive checkpoints, logs and images are not available locally. Their
compatibility, actual official-weight provenance, CUDA timing and final NUIPUI
results must be verified when running the commands above on Colab. No real-data
formal comparison or training was performed on the local MacBook.
