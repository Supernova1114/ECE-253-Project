# ECE 253 — Zero-DCE Underwater Image Enhancement (Module Guide)

> For the unified repository overview (Phase 2 H1, Fast Adaptive MSR, C3HLM GPU port, combined pipelines, and downstream v2 detection results), see [../README.md](../README.md).

This project trains the original Zero-DCE from random initialization on NUIPUI.
The main experiment uses only degraded training images and four non-reference
losses. Validation references select the best checkpoint; test references are
used only for final evaluation. UIEB is not required.

**Formal 200-epoch training has not been run locally. Run it on Colab with an
NVIDIA A100.** Synthetic CPU verification is separate from scientific results.
See [VALIDATION.md](VALIDATION.md) for the checks actually executed locally.

## Files

| File | Purpose |
| --- | --- |
| `dataset.py` | Validate/reuse fixed manifests; deterministic fallback split; RGB loading |
| `model.py` | Original seven-layer Zero-DCE, 79,416 trainable parameters |
| `losses.py` | Spatial, exposure, color and curve smoothness losses |
| `train.py` | Scratch training, explicit pretrained initialization, exact epoch-boundary resume |
| `evaluate.py` | Fixed 120-image test evaluation and CSV reports |
| `inference.py` | Independent 25-image and 33-image dataset inference |
| `baselines.py` | Explicitly documented MSR and Adaptive MSR variants |
| `visualize.py` | 300 DPI figures and accompanying numerical data |
| `utils.py` | Configuration, metrics, checkpoints and RNG handling |
| `self_test.py` | Synthetic CPU unit and end-to-end checks |
| `config.yaml` | Default experiment configuration |
| `requirements.txt` | Compatible dependency ranges; each run saves resolved versions |

All commands below run from the `code` directory. Python 3.10+ is required.
Do not upload `.venv` or `__pycache__` to Colab.

## 1. Local installation and CPU verification

```bash
cd <REPO_ROOT>/code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m compileall -q -x '/\.venv/' .
python self_test.py
python self_test.py --integration
```

The integration check generates tiny synthetic images in a temporary directory
with all 1,200 NUIPUI-style pairs and the two independent dataset sizes. It tests
split isolation, numerical ID ordering, loss formulas, forward/backward passes,
an optimizer update, checkpoint round trips, and bitwise-equivalent CPU training
between uninterrupted and resumed runs. It also exercises all four available
evaluation methods, 25+33 independent outputs, and figure generation. Temporary
test data and outputs are removed automatically. These are software checks, not
an underwater enhancement experiment. Actual official weights are not bundled.

## 2. Colab setup

Select a GPU runtime and an A100 in Colab. Upload this `code` folder to
`MyDrive/ECE253_Project/code`. Mount Drive in a Python notebook cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

In the next notebook cell:

```python
%cd /content/drive/MyDrive/ECE253_Project/code
%pip install -r requirements.txt
import torch
assert torch.cuda.is_available()
print(torch.cuda.get_device_name(0))
```

The remaining commands are shell commands. In Colab, put them in a `%%bash`
cell, beginning with `cd /content/drive/MyDrive/ECE253_Project/code`.

The expected data layout is (see [../README.md](../README.md#4-datasets--acquisition) for download & distribution instructions, and [Hou-Guojia/NUIPUI](https://github.com/Hou-Guojia/NUIPUI) for the public NUIPUI release):

```text
/content/drive/MyDrive/ECE253_Project/
├── datasets/
│   ├── NUIPUI/NUIPUI/
│   │   ├── NUI Images/LD-1/... through LD-6/...
│   │   └── Raw Images/LD-1/... through LD-6/...
│   ├── our_dataset/       # 25 JPG images
│   ├── our_dataset_2/     # 33 JPG images
│   ├── annotations/       # Legacy v1 YOLO labels (26 imgs, 87 bottles)
│   └── annotations_v2/    # Final v2 COCO JSON & YOLO labels (26 imgs, 92 bottles)
├── splits/
│   ├── NUIPUI_splits.csv
│   ├── NUIPUI_train.csv
│   ├── NUIPUI_val.csv
│   └── NUIPUI_test.csv
└── code/
```

To use Colab SSD for reads while keeping all outputs on Drive:

```bash
mkdir -p /content/ECE253_data/datasets
cp -a /content/drive/MyDrive/ECE253_Project/datasets/NUIPUI /content/ECE253_data/datasets/
cp -a /content/drive/MyDrive/ECE253_Project/datasets/our_dataset /content/ECE253_data/datasets/
cp -a /content/drive/MyDrive/ECE253_Project/datasets/our_dataset_2 /content/ECE253_data/datasets/
```

`--dataset-root` means the directory containing `NUIPUI`, `our_dataset` and
`our_dataset_2`, not the inner NUIPUI folder. It remaps the `datasets/` prefix
in CSV paths without changing the manifests. SSD storage disappears when the
runtime is recycled. `--project-root` remains the permanent Drive root for all
splits, checkpoints, logs and results. The default root is already configured.

## 3. Validate or generate the fixed split

```bash
python dataset.py \
  --project-root /content/drive/MyDrive/ECE253_Project \
  --dataset-root /content/ECE253_data/datasets
```

Existing CSVs are authoritative and never overwritten. The columns are
`image_id,category,split,input_path,reference_path`; paths are project-relative.
Each LD category must have 160 train, 20 validation and 20 test pairs. All IDs
must be unique and cover 1–1200. Inputs/references must match by category and
filename, exist on disk, and not alias each other across partitions.

If all manifests are missing, generation visits LD-1 through LD-6, sorts IDs
numerically within each category, and shuffles each 200-image list using **one
shared `random.Random(42)` instance**. The first 160 become train, the next 20
validation and the last 20 test. The split seed is fixed independently of any
training-seed change. A complete master CSV can reconstruct missing partition
CSVs, and three complete partitions can reconstruct a missing master. Ambiguous
partial manifests or conflicting existing files cause an error.

## 4. Smoke test on the actual dataset

```bash
python train.py --smoke-test --epochs 2 --batch-size 2 --device cuda \
  --run-name nuipui_check --dataset-root /content/ECE253_data/datasets
```

This uses eight training and four validation images, 32×32 resolution, and zero
loader workers. Its effective run name is `nuipui_check_smoke`. It does not
modify the fixed CSVs or use test images. Smoke checkpoints are excluded from
formal evaluation unless `--allow-smoke-checkpoint` is explicitly supplied.

## 5. Main training: random initialization

```bash
python train.py --epochs 200 --batch-size 16 --device cuda \
  --run-name zero_dce_scratch_seed42 \
  --dataset-root /content/ECE253_data/datasets
```

The defaults are 256×256 RGB, seed 42, Adam, learning rate 0.0001, weight decay
0.0001 and gradient clipping at 0.1. All convolution weights use the official
normal initialization with standard deviation 0.02; biases retain PyTorch's
Conv2d initialization, as in the original training script. There is no pretrained
network, supervised MSE, perceptual loss or reference input in the training path.

The scalar objective is:

```text
total = 1 * spatial + 10 * exposure + 5 * color + 200 * smoothness
```

Exposure target is 0.6 with 16×16 average pooling. Configure all weights and the
target in `config.yaml`. The spatial map is averaged over batch and locations;
color is averaged over images. The TV normalization sums all 24 curve channels
without dividing by channel count. Individual component CSV columns contain
**unweighted** values; `train_total` and `val_total` contain the weighted total.

**Best criterion: highest mean per-image validation RGB PSNR, at training
resolution (256×256 by default); strict improvement, earliest epoch wins ties.**
Validation runs in inference mode with all four non-reference losses plus PSNR
and SSIM. Only the 120 validation references inform selection. No test metrics
are computed during training. This is zero-reference optimization with paired
validation selection; the protocol is not reference-free model selection.

Outputs remain under the project root:

```text
checkpoints/<run>/best.pth
checkpoints/<run>/last.pth
checkpoints/<run>/epoch_0010.pth  # every 10 epochs by default
logs/<run>/history.csv
logs/<run>/config.yaml
logs/<run>/environment.json
logs/<run>/requirements-frozen.txt
```

Checkpoints contain model/optimizer/scaler states, completed epoch, effective
configuration, Python/NumPy/Torch/CUDA and data-loader RNG states, split hash,
initialization provenance, history, and historical best weights. Saves use a
temporary file followed by rename. Epoch duration includes training and
validation, excluding checkpoint I/O. First-epoch output reports peak allocated
GPU memory and an estimated remaining runtime. NaN/Inf outputs, losses,
gradients, updated parameters or validation scores fail explicitly.

Mixed precision is disabled by default. Set `mixed_precision: true` only after
checking stability in a separate CUDA run; loss math remains float32 and
gradients are unscaled before clipping. The CUDA/AMP path has not been verified
on this local CPU setup. Deterministic algorithms are enabled, TF32 disabled;
bitwise reproducibility across hardware or dependency versions is not promised.
Each run records actual versions for reproducing its environment. Requirements
use version ranges so an existing compatible Colab CUDA build can be retained.

### Resume an interrupted run

```bash
python train.py --epochs 200 --device cuda \
  --run-name zero_dce_scratch_seed42 \
  --dataset-root /content/ECE253_data/datasets \
  --resume /content/drive/MyDrive/ECE253_Project/checkpoints/zero_dce_scratch_seed42/last.pth
```

`--epochs` is the total target, not an additional epoch count. Resume is at epoch
boundaries; an interrupted partial epoch is repeated. Keep optimization, loss,
batch size, seed, smoke mode and image settings unchanged. Storage paths, device,
worker count, run name and total epochs may change, although identical results
require the same hardware/software. A fresh run refuses to overwrite existing
logs/checkpoints. To branch from an older snapshot use a new run name.

When branching into a new directory without improving the historical best, the
copied `best.pth` is explicitly inference-only. Resume that branch from `last.pth`
or a periodic checkpoint, which retains the complete training state.

### Optional pretrained initialization (a separate experiment)

```bash
python train.py --run-name zero_dce_pretrained_finetune --device cuda \
  --dataset-root /content/ECE253_data/datasets \
  --pretrained /content/drive/MyDrive/ECE253_Project/checkpoints/official/Epoch99.pth
```

This cannot be combined with `--resume`; its provenance is recorded as
`pretrained`, and it cannot be labeled the scratch baseline by `evaluate.py`.
Weights are never downloaded or loaded implicitly. Checkpoint loading uses
PyTorch's restricted `weights_only=True` mode.

## 6. Fixed test evaluation

Without official weights, run the four available methods:

```bash
python evaluate.py --device cuda --run-name zero_dce_scratch_seed42 \
  --dataset-root /content/ECE253_data/datasets
```

For all five methods, obtain the original `Epoch99.pth` from the
[official repository](https://github.com/Li-Chongyi/Zero-DCE), place it under
`checkpoints/official/`, then run:

```bash
python evaluate.py --device cuda --run-name comparison_all_five \
  --dataset-root /content/ECE253_data/datasets \
  --checkpoint /content/drive/MyDrive/ECE253_Project/checkpoints/zero_dce_scratch_seed42/best.pth \
  --official-weights /content/drive/MyDrive/ECE253_Project/checkpoints/official/Epoch99.pth
```

A separate output run name prevents overwriting the four-method comparison.
Missing or incompatible supplied weights cause an error; omitted official
weights produce an explicit skip message and no official row. The scratch
checkpoint must record scratch initialization and the matching split hash.

All methods use the same EXIF orientation correction, RGB conversion, PIL
bilinear square resize to `evaluation.image_size` (default 256), and float32
encoded RGB values in [0,1]. No linear-light conversion, border crop, Y-channel
metric, reference-based output fitting, or per-method resolution is used.
PSNR uses RGB MSE and `data_range=1.0`. SSIM uses `data_range=1.0`, channel-wise
RGB averaging, a 7×7 uniform window and sample covariance. Metrics use float
outputs **before** 8-bit PNG quantization. Square resizing changes aspect ratio
equally for all methods; reported comparisons must name the resolution.

Results under `results/<run>/evaluation/` include:

- `per_image.csv`: image ID, LD category, method, PSNR, SSIM, inference milliseconds.
- `overall.csv`: arithmetic mean and population standard deviation (`ddof=0`),
  over 120 per-image values, separately for each method.
- `per_category.csv`: the same statistics over each category's 20 images.
- `metadata.json`: configuration, checkpoint hashes, split hash, actual methods,
  hardware, resolution and timing conventions.
- `enhanced/` and `qualitative/`: all method outputs and deterministic example
  panels; the first six examples cover one image per LD category, without
  selecting examples based on test performance.

Perfect reference matches have mathematically infinite PSNR, retained as `inf`;
their count is reported and undefined PSNR dispersion is an empty CSV cell.
Finite underwater results are expected. Timing uses batch size one, three neural
warmup passes, explicit CUDA synchronization, and includes CPU↔GPU transfers
and array/tensor conversion. It excludes image decoding, resizing, metrics and
file writes. Retinex runs on CPU and networks run on the requested device, so
this is deployment latency on that setup, not a hardware-normalized speed claim.
Original timing measures the identity copy. Evaluation refuses to overwrite an
existing nonempty output folder; use a new `--run-name` with `--checkpoint`.

### Exact Retinex baseline definitions

No earlier MSR implementation was found in the local project. These are new,
documented baselines, **not claimed identical to earlier experiment results**.
Parameters are fixed in the configuration and are not fitted to the test set.

For each RGB channel with values in [0,1], MSR averages
`log(I + epsilon) - log(G_sigma(I) + epsilon)` over sigma = 15, 80 and 250 pixels,
with equal weights, epsilon = 1e-6, reflected boundaries and Gaussian truncation
at four standard deviations. Each channel is independently stretched from its
1st to 99th percentile and clipped to [0,1]. A constant-response channel retains
its original values. There is no color-restoration stage: this is MSR, not MSRCR.

Adaptive MSR is the explicitly defined local blending variant used here:

```text
Y = 0.2126 R + 0.7152 G + 0.0722 B
L = Gaussian(Y, sigma=15, reflected boundaries, truncate=4)
w = clip(1 - L, 0, 1) ** 0.8
output = clip(w * MSR(I) + (1 - w) * I, 0, 1)
```

This places greater weight on MSR in dark regions. “Adaptive MSR” has multiple
possible definitions; report this formula and do not attribute it to an
unspecified published implementation. Sigmas are pixels at evaluation resolution.

## 7. Independent real-world inference

```bash
python inference.py --device cuda --run-name zero_dce_scratch_seed42 \
  --dataset-root /content/ECE253_data/datasets
```

The script checks for exactly 25 and 33 JPG/JPEG files, case-insensitively, and
processes every image. Outputs remain separate:

```text
results/<run>/independent/our_dataset/enhanced/
results/<run>/independent/our_dataset/comparisons/
results/<run>/independent/our_dataset_2/enhanced/
results/<run>/independent/our_dataset_2/comparisons/
```

Relative subdirectories and original filenames/extensions are retained before
adding `.png`, so overlapping filenames cannot overwrite one another. Default
resolution matches evaluation; use `--image-size 0` to preserve native image
dimensions or `--image-size 512` for a different square size. Native images
require memory proportional to pixel count. Supply a new run name and an explicit
`--checkpoint` to produce a second set of results. Timings include first-call
overhead here and are not the warmed benchmark used for the paired test set.
No PSNR, SSIM or purported ground-truth accuracy is produced for these images.

## 8. Presentation figures

```bash
python visualize.py --run-name zero_dce_scratch_seed42
# For the separate five-method comparison:
python visualize.py --run-name comparison_all_five
```

Figures are 300 DPI PNGs under `results/<run>/figures/`: training/validation total
loss, four unweighted components, validation PSNR/SSIM, overall and per-LD
comparison charts, qualitative panels, and separate independent dataset panels.
Available numerical CSVs are copied into `figures/data/`. Missing training or
evaluation artifacts are explicitly reported and their corresponding charts
are skipped. For smoke-only pipeline charts use the `_smoke` run name and
`--smoke-results`. Do not use synthetic or smoke figures as final results.

## Fidelity, changes and attribution

Architecture and loss conventions were checked against the official sources:
[model.py](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/model.py),
[Myloss.py](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/Myloss.py),
[lowlight_train.py](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/lowlight_train.py).
The seven 3×3 convolutions, 32 intermediate channels, original concatenation
connections, 24 tanh outputs, eight RGB curves and `e_conv1`…`e_conv7` state-dict
keys are preserved. Forward returns the fourth-step image, eighth-step image,
and all 24 curve maps. No pooling/downsampling is used by the network.

Changes from the official scripts are explicit:

- CPU/CUDA portability, registered spatial-kernel buffers and modern PyTorch APIs;
  unused pooling/upsampling modules, unused spatial intermediates and unused
  perceptual loss code are omitted.
- Color loss uses a vector norm of squared channel differences. Forward values
  match the original fourth-power formula, with a defined zero subgradient for
  exactly equal channel means rather than a possible `sqrt(0)` backward NaN.
- Training uses fixed NUIPUI manifests and 256×256 bilinear RGB inputs without
  augmentation, 200 epochs and batch size 16, as requested for this experiment.
- Validation selection, deterministic behavior, logging, resumable checkpoints,
  numerical checks, optional AMP, evaluation, baselines and figures are added.
- No VGG or additional pretrained networks are imported.

Reference: Chunle Guo et al., *Zero-Reference Deep Curve Estimation for Low-Light
Image Enhancement*, CVPR 2020. The official repository identifies its code as
academic research under Attribution-NonCommercial 4.0 International. Preserve
upstream attribution and those terms when using the derived implementation.
