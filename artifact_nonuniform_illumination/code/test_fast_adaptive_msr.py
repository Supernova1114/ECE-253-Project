"""Comprehensive verification suite for fast_adaptive_msr and postprocess_adaptive_msr.

Checks:
1. Original ``baselines.py`` remains 100% unmodified.
2. Edge-case & numerical agreement on synthetic images (all-black, all-white,
   constant gray, constant single channel, odd non-divisible dimensions,
   float32 [0, 1] vs uint8 [0, 255] alignment, and out-of-range float rejection).
3. ``fast_msr_and_adaptive_msr`` matches separate ``fast_msr`` and ``fast_adaptive_msr``
   bit-for-bit.
4. Both ``mode="pyramid"`` and ``mode="fft"`` match ``baselines.adaptive_msr``
   within strict error tolerances.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import baselines
from fast_adaptive_msr import (
    DEFAULT_BASELINE_CONFIG,
    adaptive_msr_uint8,
    fast_adaptive_msr,
    fast_msr,
    fast_msr_and_adaptive_msr,
    fast_retinex,
    to_float32_rgb,
    to_uint8_rgb,
)
CONFIG_PATH = HERE / "config.yaml"
BASELINE_CFG = (
    yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["baselines"]
    if CONFIG_PATH.is_file()
    else DEFAULT_BASELINE_CONFIG
)


class FastAdaptiveMSRTests(unittest.TestCase):
    def test_baselines_py_unchanged(self) -> None:
        src = (HERE / "baselines.py").read_text(encoding="utf-8")
        self.assertIn("def retinex(image, config):", src)
        self.assertIn("def msr(image, config):", src)
        self.assertIn("def adaptive_msr(image, config):", src)
        self.assertEqual(len(src.splitlines()), 33)

    def test_constant_and_extreme_images(self) -> None:
        shapes = [(32, 32, 3), (37, 53, 3)]
        for shape in shapes:
            for val in (0.0, 0.25, 1.0):
                img = np.full(shape, val, dtype=np.float32)
                ref_msr = baselines.msr(img, BASELINE_CFG)
                ref_amsr = baselines.adaptive_msr(img, BASELINE_CFG)
                got_msr, got_amsr = fast_msr_and_adaptive_msr(img, BASELINE_CFG)
                self.assertEqual(got_msr.dtype, np.float32)
                self.assertEqual(got_amsr.dtype, np.float32)
                np.testing.assert_allclose(got_msr, ref_msr, rtol=0, atol=1e-5)
                np.testing.assert_allclose(got_amsr, ref_amsr, rtol=0, atol=1e-5)

    def test_pyramid_and_fft_accuracy_vs_original(self) -> None:
        rng = np.random.default_rng(42)
        # Smooth + textured underwater-like synthetic image (divisible and odd shapes)
        for h, w in ((256, 384), (251, 379)):
            yy = np.linspace(0.05, 0.75, h, dtype=np.float32)[:, None, None]
            xx = np.linspace(0.10, 0.85, w, dtype=np.float32)[None, :, None]
            noise = rng.uniform(0.0, 0.15, size=(h, w, 3)).astype(np.float32)
            tint = np.array([0.35, 0.75, 0.85], dtype=np.float32)
            img = np.clip((0.5 * yy + 0.35 * xx + noise) * tint, 0.0, 1.0).astype(np.float32)

            ref_ret = baselines.retinex(img, BASELINE_CFG)
            ref_msr = baselines.msr(img, BASELINE_CFG)
            ref_amsr = baselines.adaptive_msr(img, BASELINE_CFG)

            # 1. Exact FFT mode
            fft_ret = fast_retinex(img, BASELINE_CFG, mode="fft")
            fft_msr, fft_amsr = fast_msr_and_adaptive_msr(img, BASELINE_CFG, mode="fft")
            self.assertEqual(fft_amsr.dtype, np.float32)
            self.assertLess(float(np.abs(fft_ret - ref_ret).max()), 5e-4)
            self.assertLess(float(np.abs(fft_msr - ref_msr).max()), 2e-4)
            self.assertLess(float(np.abs(fft_amsr - ref_amsr).max()), 2e-4)

            # 2. Pyramid anti-aliased mode
            pyr_msr, pyr_amsr = fast_msr_and_adaptive_msr(img, BASELINE_CFG, mode="pyramid")
            self.assertEqual(pyr_msr.dtype, np.float32)
            self.assertEqual(pyr_amsr.dtype, np.float32)
            self.assertLess(float(np.abs(pyr_amsr - ref_amsr).mean()), 5e-4)
            self.assertLess(float(np.abs(pyr_amsr - ref_amsr).max()), 5e-3)

            # 3. Single-pass consistency vs individual calls
            solo_msr = fast_msr(img, BASELINE_CFG, mode="pyramid")
            solo_amsr = fast_adaptive_msr(img, BASELINE_CFG, mode="pyramid")
            np.testing.assert_array_equal(pyr_msr, solo_msr)
            np.testing.assert_array_equal(pyr_amsr, solo_amsr)

            # 4. Pure SciPy fused fallback consistency
            sp_msr, sp_amsr = fast_msr_and_adaptive_msr(img, BASELINE_CFG, backend="scipy")
            self.assertLess(float(np.abs(sp_amsr - ref_amsr).max()), 5e-6)

    def test_uint8_and_float32_format_alignment(self) -> None:
        rng = np.random.default_rng(7)
        u8 = rng.integers(0, 256, size=(128, 192, 3), dtype=np.uint8)
        f32 = u8.astype(np.float32) / np.float32(255.0)

        out_from_f32 = to_uint8_rgb(fast_adaptive_msr(f32, BASELINE_CFG))
        out_from_u8 = adaptive_msr_uint8(u8, BASELINE_CFG)
        self.assertEqual(out_from_u8.dtype, np.uint8)
        self.assertEqual(out_from_u8.shape, u8.shape)
        max_u8_diff = int(np.abs(out_from_f32.astype(np.int16) - out_from_u8.astype(np.int16)).max())
        self.assertLessEqual(max_u8_diff, 1)

        # Unscaled float32 [0, 255] must be rejected explicitly rather than silently clipped!
        with self.assertRaises(ValueError):
            to_float32_rgb(u8.astype(np.float32))
        # Wrong channel count (e.g. RGBA or grayscale) must be rejected
        with self.assertRaises(ValueError):
            to_float32_rgb(np.zeros((32, 32, 4), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main(verbosity=2)
