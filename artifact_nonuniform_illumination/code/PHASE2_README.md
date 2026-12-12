# ECE253 Zero-DCE Phase II

Phase II adds nine experiment configurations, three optional loss terms, and a
read-only dataset audit. The new objectives are experimental hypotheses. Their
effect on enhancement quality still needs to be measured on validation data.

## Audit against the official implementation

| Item | Finding |
| --- | --- |
| Exposure | Official code squares the difference between the patch mean and target. The existing implementation uses the same squared L2 penalty, with 16×16 nonoverlapping patches and target 0.6 by default. The patch size was already configurable. |
| Color constancy | Both compute the L2 norm of the **squared** differences between spatially averaged RGB channels, equivalent to the square root of summed fourth powers. The local vector norm defines a zero gradient when all three means match, avoiding the singular backward path of the upstream square root. |
| Spatial consistency | Both use the RGB mean, 4×4 average pooling, and four signed directional differences with zero padding. Both square the difference between input and enhanced directional responses, sum the four directions, and average over patches and batch. Upstream reverses the argument order at the call site, which leaves the squared term unchanged. Upstream calculates two intermediate terms that are unused in the returned loss. |
| Smoothness | Both sum squared vertical and horizontal differences across all 24 curve channels. Each direction is divided by its spatial neighbor count, and the result is multiplied by 2 and divided by batch size. The total objective applies weight 200. |
| Curves and architecture | Both apply eight RGB updates of the form x + r(x² − x). Negative r brightens intermediate intensities. The 24 curve maps are bounded by tanh in [−1, 1]. Seven convolution layers and 79,416 trainable parameters remain in use. |
| Input preprocessing | Both use 256×256 channel-first RGB in [0, 1] for RGB source images. The local loader explicitly converts to RGB, corrects EXIF orientation and resizes with bilinear interpolation. Upstream assumes RGB inputs and uses legacy PIL antialias resizing. |
| Optimization | Both use Adam, learning rate 0.0001, weight decay 0.0001, and gradient norm clipping at 0.1. Convolution weights use normal initialization with mean 0 and standard deviation 0.02. Biases retain the framework defaults. The local batch size is 16 versus 8 upstream. Local deterministic seeding and epoch checkpoints differ from upstream's shuffled list and step snapshots. |
| Validation | The local trainer evaluates mean per-image RGB PSNR with data range 1.0 at the training resolution and selects the earliest epoch attaining the maximum validation PSNR. Upstream's training loop has no paired validation or best-PSNR checkpoint selection. |

Audit sources are the official [model](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/model.py),
[losses](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/Myloss.py),
[trainer](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/lowlight_train.py),
and [data loader](https://github.com/Li-Chongyi/Zero-DCE/blob/master/Zero-DCE_code/dataloader.py).
No baseline loss correction was needed. Original YAML keys retain the same
objective and component names. The trainer logs the new `chroma` component
automatically when enabled. The `color` column continues to report the unweighted
legacy color statistic even when its objective weight is zero.

## Optional objectives

Let I be the degraded RGB input, J the enhanced RGB output and P the mean across
nonoverlapping grayscale patches. Grayscale is the arithmetic mean of RGB.

- **Input-relative chromaticity.** For each channel,
  `C_c(X) = X_c / (R + G + B + epsilon)`. Use
  `w = clip(mean_RGB(I) / 0.05, 0, 1)` and
  `L_chroma = sum(w * mean_RGB(abs(C(J) - C(I)))) / (sum(w) + epsilon)`.
  Both epsilons are 1e-6. The reduction is across pixels and the batch.
  Black inputs carry zero reliability weight. The weight of this new term
  is independent of the legacy color weight and its numerical scale can differ.
- **Margin exposure.** Use
  `mean(relu(abs(P(J) - E) - delta)^2)`. Initial E = 0.40 and delta = 0.08
  give a zero-penalty interval [0.32, 0.48].
- **Adaptive exposure.** Apply a stride-one 64×64 box filter to grayscale I, with
  replicated borders and padding of 31 pixels before and 32 after on each axis.
  Pool the resulting image onto the same grid as P(I). For each patch,
  `T = clip(E0 + gamma * (P(I) - P(box(I))), minimum, maximum)`.
  The objective is `mean((P(J) - T)^2)`. Initial settings are E0 = 0.40,
  gamma = 0.30, minimum = 0.25 and maximum = 0.55, with 16×16 patches.
  The target is computed from I outside the gradient graph.

All three terms use degraded inputs and enhanced outputs. Validation reference
images enter metric computation for checkpoint selection only. The held-out
test set plays no role in choosing the objective or its weights.

## Experiment configurations

The full, standalone YAML files are in `code/configs/`. The local checkout
contained `config.yaml` but no A–D YAMLs to compare directly. The new files use
the existing schema and the Experiment D settings stated in the project brief.
If D on Drive has additional settings that matter for your comparison, verify
them before interpreting the experiments as controlled ablations.

| YAML file | Exposure mode | Target | Patch | Original color weight | Chroma weight |
| --- | --- | ---: | ---: | ---: | ---: |
| `exp_E.yaml` | Original | 0.60 | 16 | 1 | 0 |
| `exp_F.yaml` | Original | 0.40 | 16 | 0 | 0 |
| `exp_G.yaml` | Original | 0.40 | 32 | 1 | 0 |
| `exp_H1.yaml` | Original | 0.40 | 16 | 0 | 1 |
| `exp_H2.yaml` | Original | 0.40 | 16 | 0 | 5 |
| `exp_I1.yaml` | Margin | 0.40 | 16 | 1 | 0 |
| `exp_I2.yaml` | Adaptive | 0.40 | 16 | 1 | 0 |
| `exp_J1.yaml` | Margin | 0.40 | 16 | 0 | 1 |
| `exp_J2.yaml` | Adaptive | 0.40 | 16 | 0 | 1 |

All use 20 epochs, 256×256 images, batch size 16, Adam, learning rate and
weight decay 1e-4, gradient clipping 0.1, seed 42, FP32, and no augmentation.
The commands start from scratch. Use `loss.exposure_mode` to choose an exposure
objective and `loss.exposure_margin` to set delta. Adaptive options are under
`loss.adaptive` as `window`, `gamma`, `minimum`, and `maximum`.
Edit `loss.weights.chroma` in a copy of J1 or J2 after reviewing H1 and H2
validation results and pass a new `--run-name` for the follow-up run.
Set `loss.weights.color` above zero only if the experiment calls for both terms.

## Colab preparation

Merge the new files and the updated `losses.py` and `self_test.py` into the
existing Drive code directory. Keep the existing `configs/exp_A.yaml` through
`exp_D.yaml` on Drive. Select a GPU runtime and run this Python cell.

```python
from google.colab import drive
from collections import Counter
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/ECE253_Project")
code = project / "code"
ssd = Path("/content/ECE253_data/datasets")
drive_data = project / "datasets"
if not (code / "train.py").is_file() or not (code / "configs/exp_J2.yaml").is_file():
    raise FileNotFoundError(f"Verify the project path and Phase II files under {code}")

requirements = code / "requirements.txt"
probe = """
from importlib.metadata import version
from pathlib import Path
from packaging.requirements import Requirement
import sys
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.strip() and not line.lstrip().startswith('#'):
        requirement = Requirement(line)
        if version(requirement.name) not in requirement.specifier:
            raise RuntimeError(f'Installed version does not meet {requirement}')
import torch, numpy, PIL, yaml, scipy, skimage, matplotlib
"""
check = [sys.executable, "-c", probe, str(requirements)]
if subprocess.run(check, capture_output=True).returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(requirements)], check=True)
    subprocess.run(check, check=True)

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU runtime and rerun this preparation cell.")
print(torch.cuda.get_device_name(0))

os.chdir(code)
sys.path.insert(0, str(code))
from compare_methods import read_fixed_manifests
from dataset import CATEGORIES, resolve_data_path

# Read the four existing CSVs and verify split agreement before any copy.
manifests, digest, _ = read_fixed_manifests(project, ssd)
master = manifests["splits"]
expected = {
    kind: {resolve_data_path(row[kind], project, ssd) for row in master}
    for kind in ("input_path", "reference_path")
}
destinations = expected["input_path"] | expected["reference_path"]
missing = sorted(path for path in destinations if not path.is_file() or not path.stat().st_size)

if missing:
    pairs = [(drive_data / path.relative_to(ssd), path) for path in missing]
    bad_sources = [source for source, _ in pairs if not source.is_file() or not source.stat().st_size]
    if bad_sources:
        raise FileNotFoundError(f"Extract the existing Drive dataset to {drive_data} first. Missing {bad_sources[0]}")
    ssd.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nuipui-copy-", dir=ssd) as temporary:
        staging = Path(temporary) / "image.part"
        for source, destination in pairs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, staging)
            staging.replace(destination)
    print(f"Copied {len(pairs)} missing or empty images from Drive.")
else:
    print("NUIPUI is already present on the SSD.")

for paths in expected.values():
    if not all(path.is_file() and path.stat().st_size for path in paths):
        raise RuntimeError("One or more manifest images are still missing.")
    parents = {path.parent for path in paths}
    counts = Counter({
        parent.name: sum(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                         for p in parent.iterdir())
        for parent in parents
    })
    if counts != Counter({category: 200 for category in CATEGORIES}):
        raise ValueError(f"Unexpected category image counts: {counts}")
print(f"Verified 1,200 pairs and the existing 960/120/120 split. SHA256 {digest}")
```

This cell assumes the source on Drive follows the extracted NUIPUI layout in
the manifest. It can resume an interrupted SSD copy by filling in missing or
empty files. It checks presence and counts rather than decoding or hashing every
image. Splits, checkpoints, logs, configs, and results stay in Drive.

## Training commands

Each line below is independent. Run only the experiments you have selected.
The existing trainer refuses to reuse a populated run directory for a fresh run.
A short CUDA smoke test can use the same command with
`--smoke-test --epochs 1 --run-name phase2_check`.

```bash
cd /content/drive/MyDrive/ECE253_Project/code
python train.py --config configs/exp_E.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_F.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_G.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_H1.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_H2.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_I1.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_I2.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_J1.yaml --dataset-root /content/ECE253_data/datasets --device cuda
python train.py --config configs/exp_J2.yaml --dataset-root /content/ECE253_data/datasets --device cuda
```

## Diagnostics

```bash
cd /content/drive/MyDrive/ECE253_Project/code
python diagnostics.py --dataset-root /content/ECE253_data/datasets --device cuda
```

The validation scan compares input, reference, official `Epoch99.pth`, original
scratch `best.pth` and `last.pth`, and modified `exp_D/best.pth`. Use
`--original-best`, `--original-final`, `--modified`, or `--official-weights` to
provide alternate checkpoint paths. The CSV records the selected epoch so the
final checkpoint can be checked against the completed training log. Missing
default `official/Epoch99.pth` or `zero_dce_scratch_seed42_l4/last.pth` weights are gracefully recorded as `omitted_missing_weights` (unless explicitly supplied on the CLI). The three scratch checkpoints
require matching split hashes and recorded scratch initialization.

`results/phase2_diagnostics/` contains validation per-image statistics, raw
patch brightness records, overall and per-category summaries, model sources,
settings and duplicate candidates. A new `--output-name` is required for each
repeat. Near-black uses mean RGB ≤ 0.05. Near-saturation uses any RGB channel
≥ 0.95. Patch records use a nonoverlapping grid and omit partial border patches.

The duplicate audit compares references across different splits. It reports
identical file bytes, identical native EXIF-corrected RGB pixels, and near-match
candidates. Near matches must pass both a grayscale 64-bit difference-hash
Hamming distance ≤ 5 and a 32×32 RGB thumbnail mean absolute error ≤ 0.06 on
[0, 1]. Use `--hash-distance` and `--thumbnail-mae` to change those thresholds.
This heuristic can miss crops, rotations or edited matches. Review candidate
pairs manually before drawing conclusions. Use `--duplicates-only` to run the
audit without model checkpoints, or `--skip-duplicates` for validation-only
statistics. The audit reads held-out **reference files** solely to detect
cross-split overlap and never uses them to tune the enhancement model.

## Local verification and files

Run the local checks from `code/` with the project environment active.

```bash
python -m py_compile losses.py diagnostics.py self_test.py
python self_test.py --integration
```

The Phase II test exercises random, black, white, gray, near-black, blue, green,
and mixed dark/bright tensors. It checks scalar loss shapes, target-map shape,
analytic cases, finite gradients and backward propagation for all nine configs.
The existing integration test covers synthetic training, validation-based
checkpoint selection, reproduction after resume, and the existing evaluation
and inference pipelines.

Local results on macOS CPU passed compilation and all four unit tests, including
all nine configuration backpropagations. The existing integration test passed
with identical model parameters after resume. A separate one-epoch synthetic
J2 CLI run saved a scratch checkpoint and logged training and validation chroma
loss. The diagnostic CLI ran with four synthetic checkpoints on 120 synthetic
validation pairs and scanned 1,200 reference files, detecting planted byte and
pixel duplicates. The Colab preparation cell passed Python syntax checking.

Modified files are `losses.py` and `self_test.py`. New files are
`diagnostics.py`, this README, and the nine YAML files above. Real Drive
checkpoints and data, the Colab setup cell, and CUDA are pending verification
on Colab. No formal Phase II training was run locally.
