# Local validation record

Validated on macOS ARM64 using Python 3.10.5 and PyTorch 2.14.1, CPU only.
All execution checks used synthetic data in a temporary directory. No actual
NUIPUI data or official pretrained weights were available in the local project.
No formal training was run.

Commands executed successfully:

```bash
code/.venv/bin/python -m compileall -q -x '/\.venv/' code
code/.venv/bin/python code/self_test.py --integration
```

Results:

- All Python source files compile.
- Three CPU unit tests pass, covering architecture, losses, gradients,
  optimization, checkpoint formats, RNG restoration, metrics and Retinex.
- Seven convolution layers and exactly **79,416 trainable parameters** verified.
- Non-square RGB input `(2, 3, 32, 40)` produces two image tensors of that shape
  and curve maps `(2, 24, 32, 40)`.
- Four loss values and parameter gradients are finite; one Adam update changes
  model weights. Formula checks verify official loss reductions, including the
  TV channel sum and color fourth powers. Gray-image color gradients are finite.
- Model and optimizer checkpoint round trips succeed. A raw state dictionary
  with the official parameter names loads strictly. Actual official pretrained
  weights have not been tested.
- Fixed 960/120/120 splitting, one shared seed-42 RNG and numerical sorting pass.
  Duplicate input paths are rejected, and training samples load no references.
- Scratch checkpoints record no pretrained path.
- A one-epoch run resumed for epoch two yields **bitwise-identical CPU model
  parameters** and identical final losses/validation metrics to an uninterrupted
  two-epoch synthetic smoke run.
- Four-method evaluation produces 480 per-image records from exactly 120 test
  IDs. The unavailable official baseline is explicitly omitted.
- Both independent synthetic sets produce all enhanced images and comparison
  figures: 25 in one output tree and 33 in the other.
- Visualization generates all five summary plots, qualitative comparisons,
  independent comparisons and numerical CSV copies.

Not yet validated: CUDA/A100 execution, mixed precision, a complete real-data
training run, actual official-weight baseline results, and real-data enhancement
quality. Use the Colab commands in `README.md` for those experiments. The unit
tests and integration fixtures are retained in `self_test.py` for reproduction.
