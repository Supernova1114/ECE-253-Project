"""Configuration, reproducibility, checkpoints, and shared metric conventions."""

import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from model import ZeroDCE, verify_parameter_count


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--project-root")
    parser.add_argument("--dataset-root")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--run-name")
    return parser


def load_config(args):
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for key in ("project_root", "dataset_root", "device", "run_name", "epochs", "batch_size"):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if Path(config["run_name"]).name != config["run_name"] or config["run_name"] in {"", ".", ".."}:
        raise ValueError("run_name must be one directory name")
    for key in ("epochs", "batch_size", "checkpoint_interval"):
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    if config["image_size"] < max(4, config["loss"]["exposure_patch"]):
        raise ValueError("image_size is too small for the loss pooling windows")
    if config["evaluation"]["image_size"] < 7:
        raise ValueError("Evaluation size must be at least 7 for SSIM")
    return config


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def capture_rng(generator):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact resume requires the same CUDA device count")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    generator.set_state(state["loader"].cpu())


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_model(path, device):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Weights are required; random substitution is forbidden: {path}")
    payload = load_checkpoint(path)
    state = payload["model"] if "model" in payload else payload
    model = ZeroDCE().to(device)
    model.load_state_dict(state, strict=True)
    verify_parameter_count(model)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(f"Non-finite weights in {path}")
    return model.eval()


def finite_tensor(value, name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"NaN/Inf detected in {name}")


def rgb_metrics(prediction, reference):
    if prediction.shape != reference.shape or prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError("Metrics require matching HWC RGB images")
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all():
        raise FloatingPointError("Non-finite metric input")
    # RGB PSNR; RGB SSIM with a 7x7 uniform window and sample covariance.
    return {"psnr": float(peak_signal_noise_ratio(reference, prediction, data_range=1.0)),
            "ssim": float(structural_similarity(reference, prediction, data_range=1.0,
                                                channel_axis=-1, win_size=7,
                                                gaussian_weights=False, use_sample_covariance=True))}


def tensor_rgb(tensor):
    finite_tensor(tensor, "output")
    return tensor.detach().float().cpu().permute(1, 2, 0).numpy().clip(0, 1)


def save_rgb(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)).save(path)


def write_table(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def record_environment(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "environment.json", {"python": sys.version, "platform": platform.platform(),
               "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    result = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True)
    (directory / "requirements-frozen.txt").write_text(result.stdout, encoding="utf-8")
