"""CPU checks on synthetic data only; --integration exercises all command lines."""

import argparse
import copy
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from PIL import Image

from baselines import adaptive_msr, msr
from dataset import NUIPUIDataset, ensure_splits, split_digest, validate_rows
from losses import (AdaptiveExposureLoss, ChromaticityPreservationLoss, ColorConstancyLoss,
                    ExposureControlLoss, IlluminationSmoothnessLoss, MarginExposureLoss,
                    SpatialConsistencyLoss, ZeroDCELoss)
from model import ZeroDCE, initialize_random, verify_parameter_count
from utils import (capture_rng, load_checkpoint, load_model, restore_rng, rgb_metrics,
                   save_checkpoint, seed_everything)

HERE = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((HERE / "config.yaml").read_text())


def make_fixture(root):
    """Tiny synthetic files with the exact real manifest layout and sample counts."""
    rng = np.random.default_rng(100)
    for category in range(1, 7):
        for index in range((category-1)*200+1, category*200+1):
            reference = rng.integers(50, 240, (16, 16, 3), dtype=np.uint8)
            original = (reference.astype(np.float32) * np.array([.3, .5, .6])).astype(np.uint8)
            for folder, array in (("NUI Images", original), ("Raw Images", reference)):
                path = root / "datasets/NUIPUI/NUIPUI" / folder / f"LD-{category}" / f"{index}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(array).save(path)
    for name, count in (("our_dataset", 25), ("our_dataset_2", 33)):
        directory = root / "datasets" / name
        directory.mkdir(parents=True)
        for index in range(1, count+1):
            Image.fromarray(rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)).save(directory / f"{index}.JPG")


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        seed_everything(42)

    def test_phase_two_loss_edges_and_configurations(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            shape = (2, 3, 32, 48)
            dark_bright = torch.zeros(shape, device=device)
            dark_bright[..., :24] = .002
            dark_bright[..., 24:] = .85
            blue = torch.zeros(shape, device=device)
            blue[:, 2] = .9
            green = torch.roll(blue, -1, dims=1)
            fixtures = {
                "random": torch.rand(shape, device=device),
                "black": torch.zeros(shape, device=device),
                "white": torch.ones(shape, device=device),
                "gray": torch.full(shape, .4, device=device),
                "near_black": torch.full(shape, 1e-9, device=device),
                "blue": blue, "green": green, "dark_bright": dark_bright,
            }
            adaptive = AdaptiveExposureLoss()
            chroma = ChromaticityPreservationLoss()
            margin = MarginExposureLoss()
            for name, image in fixtures.items():
                with self.subTest(device=device, fixture=name):
                    target = adaptive.target_map(image)
                    self.assertEqual(target.shape, (2, 1, 2, 3))
                    self.assertTrue(((target >= .25) & (target <= .55)).all())
                    for output in (image, torch.roll(image, 1, dims=1)*.7):
                        for objective in (lambda j: adaptive(image, j),
                                          lambda j: chroma(image, j), margin):
                            enhanced = output.detach().clone().requires_grad_()
                            value = objective(enhanced)
                            self.assertEqual(value.shape, ())
                            self.assertTrue(torch.isfinite(value))
                            value.backward()
                            self.assertTrue(torch.isfinite(enhanced.grad).all())
            torch.testing.assert_close(adaptive.target_map(fixtures["white"]),
                                       torch.full((2, 1, 2, 3), .4, device=device))
            self.assertLess(adaptive.target_map(dark_bright)[0, 0, 0, 0].item(), .4)
            self.assertGreater(adaptive.target_map(dark_bright)[0, 0, 0, -1].item(), .4)
            self.assertEqual(margin(fixtures["gray"]).item(), 0)
            self.assertAlmostEqual(margin(fixtures["white"]).item(), .52**2, places=6)
            self.assertEqual(chroma(fixtures["black"], blue).item(), 0)
            self.assertAlmostEqual(chroma(blue, green).item(), 2/3, places=5)
            self.assertAlmostEqual(chroma(blue, torch.zeros_like(blue)).item(), 1/3, places=5)

            model = ZeroDCE().to(device)
            self.assertEqual(verify_parameter_count(model), 79416)
            image = fixtures["random"]
            for name in ("E", "F", "G", "H1", "H2", "I1", "I2", "J1", "J2"):
                config = yaml.safe_load((HERE / "configs" / f"exp_{name}.yaml").read_text())
                criterion = ZeroDCELoss(config["loss"]).to(device)
                model.zero_grad(set_to_none=True)
                _, enhanced, curves = model(image)
                loss, components = criterion(image, enhanced, curves)
                self.assertEqual("chroma" in components, name.startswith(("H", "J")))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_model_loss_backward_and_checkpoint(self):
        model = ZeroDCE()
        initialize_random(model)
        self.assertEqual(verify_parameter_count(model), 79416)
        self.assertEqual(len([m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]), 7)
        self.assertEqual(set(model.state_dict()), {f"e_conv{i}.{k}" for i in range(1, 8) for k in ("weight", "bias")})
        inputs = torch.rand(2, 3, 32, 40)
        intermediate, output, curves = model(inputs)
        self.assertEqual(intermediate.shape, inputs.shape)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(curves.shape, (2, 24, 32, 40))
        reconstructed = inputs
        for index, curve in enumerate(curves.chunk(8, 1)):
            reconstructed = reconstructed + curve*(reconstructed.square()-reconstructed)
            if index == 3:
                torch.testing.assert_close(reconstructed, intermediate)
        torch.testing.assert_close(reconstructed, output)
        self.assertTrue(((output >= 0) & (output <= 1)).all())
        loss, parts = ZeroDCELoss(CONFIG["loss"])(inputs, output, curves)
        self.assertTrue(all(torch.isfinite(v).all() for v in [loss, *parts.values()]))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        before = model.e_conv1.weight.detach().clone()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), .1, error_if_nonfinite=True)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.e_conv1.weight))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth"
            generator = torch.Generator().manual_seed(42)
            save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "epoch": 1, "config": CONFIG, "rng": capture_rng(generator)})
            restored = load_model(path, torch.device("cpu"))
            torch.testing.assert_close(model(inputs)[1], restored(inputs)[1], rtol=0, atol=0)
            optimizer2 = torch.optim.Adam(restored.parameters())
            optimizer2.load_state_dict(load_checkpoint(path)["optimizer"])
            self.assertEqual(len(optimizer2.state), len(optimizer.state))
            raw = Path(directory) / "official_format.pth"
            torch.save(model.state_dict(), raw)
            load_model(raw, torch.device("cpu"))

    def test_original_loss_formulas_and_zero_gradient(self):
        x, y = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
        means = y.mean((2, 3), keepdim=True)
        r, g, b = means.chunk(3, 1)
        expected_color = ((r-g)**4 + (r-b)**4 + (b-g)**4).sqrt()
        torch.testing.assert_close(ColorConstancyLoss()(y), expected_color)
        pooled_x = torch.nn.functional.avg_pool2d(x.mean(1, keepdim=True), 4)
        pooled_y = torch.nn.functional.avg_pool2d(y.mean(1, keepdim=True), 4)
        padded = torch.nn.functional.pad(pooled_x-pooled_y, (1, 1, 1, 1))
        center = padded[:, :, 1:-1, 1:-1]
        expected_spatial = sum((center-neighbor).square() for neighbor in (
            padded[:, :, 1:-1, :-2], padded[:, :, 1:-1, 2:],
            padded[:, :, :-2, 1:-1], padded[:, :, 2:, 1:-1]))
        torch.testing.assert_close(SpatialConsistencyLoss()(x, y), expected_spatial)
        expected_exposure = (y.mean(1).reshape(2, 2, 16, 2, 16).mean((2, 4))-.6).square().mean()
        torch.testing.assert_close(ExposureControlLoss()(y), expected_exposure)
        curves = torch.rand(2, 24, 16, 20)
        expected_tv = 2*24*((curves[:, :, 1:]-curves[:, :, :-1]).square().mean() +
                            (curves[:, :, :, 1:]-curves[:, :, :, :-1]).square().mean())
        torch.testing.assert_close(IlluminationSmoothnessLoss()(curves), expected_tv)
        gray = torch.full((1, 3, 16, 16), .5, requires_grad=True)
        ColorConstancyLoss()(gray).mean().backward()
        self.assertTrue(torch.isfinite(gray.grad).all())

    def test_rng_metrics_and_baselines(self):
        generator = torch.Generator().manual_seed(42)
        state = capture_rng(generator)
        def samples():
            return random.random(), np.random.rand(), torch.rand(3), torch.randperm(8, generator=generator)
        first = samples()
        restore_rng(state, generator)
        second = samples()
        self.assertEqual(first[:2], second[:2])
        for a, b in zip(first[2:], second[2:]):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        x = np.full((16, 16, 3), .25, np.float32)
        y = np.full((16, 16, 3), .5, np.float32)
        self.assertAlmostEqual(rgb_metrics(x, y)["psnr"], 12.0411998266, places=5)
        for image in (x, np.zeros_like(x), np.ones_like(x), np.random.rand(16, 16, 3).astype(np.float32)):
            for function in (msr, adaptive_msr):
                output = function(image, CONFIG["baselines"])
                self.assertEqual(output.shape, image.shape)
                self.assertTrue(np.isfinite(output).all())
                self.assertTrue(((output >= 0) & (output <= 1)).all())


def integration_test():
    with tempfile.TemporaryDirectory(prefix="ece253-test-") as temporary:
        root = Path(temporary)
        make_fixture(root)
        rows = ensure_splits(root)
        original_digest = split_digest(rows)
        self = unittest.TestCase()
        self.assertEqual(original_digest, split_digest(ensure_splits(root)))
        # Check the single-RNG, numeric-sort procedure independently.
        rng = random.Random(42)
        for category in range(1, 7):
            ids = list(range((category-1)*200+1, category*200+1))
            rng.shuffle(ids)
            expected = set(ids[:160])
            actual = {int(r["image_id"]) for r in rows if r["split"] == "train" and r["category"] == f"LD-{category}"}
            self.assertEqual(actual, expected)
        train_data = NUIPUIDataset(rows, "train", root, size=32)
        with patch("dataset.load_rgb", return_value=np.zeros((32, 32, 3), np.float32)) as loader:
            item = train_data[0]
            self.assertNotIn("reference", item)
            self.assertEqual(loader.call_count, 1)
            self.assertIn("NUI Images", str(loader.call_args.args[0]))
        bad = copy.deepcopy(rows)
        bad[0]["input_path"] = bad[-1]["input_path"]
        with self.assertRaises(ValueError):
            validate_rows(bad, root, check_files=False)
        config = copy.deepcopy(CONFIG)
        config.update(project_root=str(root), device="cpu", num_workers=0, checkpoint_interval=1)
        config["evaluation"]["image_size"] = 32
        config["evaluation"]["qualitative_count"] = 2
        config["baselines"]["sigmas"] = [1, 2, 4]
        config_path = root / "test_config.yaml"
        config_path.write_text(yaml.safe_dump(config))
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        def run(script, *args):
            command = [sys.executable, str(HERE / script), "--config", str(config_path), *map(str, args)]
            completed = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
            print(completed.stdout, end="")
        run("train.py", "--run-name", "resume", "--smoke-test", "--epochs", "1")
        saved = root / "checkpoints/resume_smoke/last.pth"
        self.assertEqual(load_checkpoint(saved)["initialization"], {"mode": "scratch", "pretrained_path": None})
        run("train.py", "--run-name", "resume", "--smoke-test", "--epochs", "2", "--resume", saved)
        run("train.py", "--run-name", "continuous", "--smoke-test", "--epochs", "2")
        resumed = load_checkpoint(saved)
        continuous = load_checkpoint(root / "checkpoints/continuous_smoke/last.pth")
        for key in resumed["model"]:
            torch.testing.assert_close(resumed["model"][key], continuous["model"][key], rtol=0, atol=0)
        for key in ("train_total", "val_total", "val_psnr", "val_ssim"):
            self.assertEqual(resumed["history"][-1][key], continuous["history"][-1][key])
        self.assertTrue((root / "checkpoints/resume_smoke/epoch_0002.pth").exists())
        best = root / "checkpoints/resume_smoke/best.pth"
        run("evaluate.py", "--run-name", "resume_smoke", "--checkpoint", best, "--allow-smoke-checkpoint")
        from visualize import read_table
        evaluated = read_table(root / "results/resume_smoke/evaluation_smoke/per_image.csv")
        self.assertEqual(len(evaluated), 120*4)
        self.assertEqual({r["image_id"] for r in evaluated}, {r["image_id"] for r in rows if r["split"] == "test"})
        run("inference.py", "--run-name", "resume_smoke", "--checkpoint", best, "--image-size", "32")
        for name, count in (("our_dataset", 25), ("our_dataset_2", 33)):
            for directory in ("enhanced", "comparisons"):
                self.assertEqual(len(list((root / "results/resume_smoke/independent" / name / directory).glob("*.png"))), count)
        run("visualize.py", "--run-name", "resume_smoke", "--smoke-results")
        self.assertEqual(len(list((root / "results/resume_smoke/figures").glob("*.png"))), 5)
        print("PASS: split isolation, scratch provenance, exact CPU resume, evaluation, 25+33 inference and figures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integration", action="store_true")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CoreTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.integration:
        integration_test()
