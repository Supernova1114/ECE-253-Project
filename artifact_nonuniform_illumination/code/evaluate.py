"""Evaluate the fixed 120-image test set under identical RGB metric conventions."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from baselines import adaptive_msr, msr
from dataset import CATEGORIES, ensure_splits, load_rgb, resolve_data_path, split_digest, to_tensor
from utils import (common_parser, get_device, load_checkpoint, load_config, load_model,
                   record_environment, rgb_metrics, save_rgb, seed_everything,
                   tensor_rgb, write_json, write_table)
from visualize import comparison_figure


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(rows, group):
    result = []
    for method in dict.fromkeys(r["method"] for r in rows):
        categories = CATEGORIES if group else ["overall"]
        for category in categories:
            selected = [r for r in rows if r["method"] == method and
                        (not group or r["category"] == category)]
            entry = {"method": method, "category": category, "count": len(selected)}
            for metric in ("psnr", "ssim", "inference_ms"):
                values = np.array([r[metric] for r in selected], dtype=np.float64)
                entry[f"{metric}_mean"] = float(values.mean())
                # Exact matches have infinite PSNR; undefined dispersion is left empty.
                entry[f"{metric}_std"] = float(values.std(ddof=0)) if np.isfinite(values).all() else ""
            entry["exact_matches"] = sum(np.isposinf(r["psnr"]) for r in selected)
            result.append(entry)
    return result


def evaluate(args):
    config = load_config(args)
    seed_everything(config["seed"], config["deterministic"])
    device = get_device(config["device"])
    rows = ensure_splits(config["project_root"], config["dataset_root"])
    test = sorted((r for r in rows if r["split"] == "test"), key=lambda r: int(r["image_id"]))
    root = Path(config["project_root"])
    checkpoint = Path(args.checkpoint) if args.checkpoint else root / "checkpoints" / config["run_name"] / "best.pth"
    state = load_checkpoint(checkpoint)
    if state.get("initialization", {}).get("mode") != "scratch":
        raise ValueError("The scratch comparison requires a checkpoint with recorded scratch provenance")
    if state.get("split_digest") != split_digest(rows):
        raise ValueError("Checkpoint split differs from evaluation split")
    is_smoke = state.get("config", {}).get("smoke_test", False)
    if is_smoke and not args.allow_smoke_checkpoint:
        raise ValueError("Smoke checkpoint is not a formal experiment; use --allow-smoke-checkpoint only for pipeline checks")
    scratch = load_model(checkpoint, device)
    official = load_model(args.official_weights, device) if args.official_weights else None
    if official is None:
        print("Official pretrained baseline OMITTED: no --official-weights supplied")
    size = config["evaluation"]["image_size"]
    destination = root / "results" / config["run_name"] / ("evaluation_smoke" if is_smoke else "evaluation")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Evaluation already exists: {destination}; use a new --run-name with --checkpoint")
    destination.mkdir(parents=True, exist_ok=True)
    record_environment(destination)
    models = {"Zero-DCE scratch": scratch}
    if official is not None:
        models = {"Zero-DCE official": official, **models}
    with torch.inference_mode():
        warm = torch.zeros(1, 3, size, size, device=device)
        for model in models.values():
            for _ in range(3):
                model(warm)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    # Warm SciPy paths too; warmup and decoding are excluded from per-image time.
    msr(np.full((size, size, 3), .5, dtype=np.float32), config["baselines"])
    adaptive_msr(np.full((size, size, 3), .5, dtype=np.float32), config["baselines"])
    qualitative_ids = []
    for rank in range(20):
        for category in CATEGORIES:
            qualitative_ids.append([r["image_id"] for r in test if r["category"] == category][rank])
    qualitative_ids = set(qualitative_ids[:config["evaluation"]["qualitative_count"]])
    results = []
    for index, row in enumerate(test, 1):
        original = load_rgb(resolve_data_path(row["input_path"], root, config["dataset_root"]), size)
        reference = load_rgb(resolve_data_path(row["reference_path"], root, config["dataset_root"]), size)
        outputs = {}
        methods = ["Original", "MSR", "Adaptive MSR", *models]
        for method in methods:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            began = time.perf_counter()
            if method == "Original":
                output = original.copy()
            elif method == "MSR":
                output = msr(original, config["baselines"])
            elif method == "Adaptive MSR":
                output = adaptive_msr(original, config["baselines"])
            else:
                with torch.inference_mode():
                    _, enhanced, _ = models[method](to_tensor(original).unsqueeze(0).to(device))
                    output = tensor_rgb(enhanced[0])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            milliseconds = (time.perf_counter()-began)*1000
            metrics = rgb_metrics(output, reference)
            outputs[method] = output
            results.append({"image_id": row["image_id"], "category": row["category"], "method": method,
                            **metrics, "inference_ms": milliseconds})
            save_rgb(destination / "enhanced" / method.replace(" ", "_") / row["category"] /
                     f"{row['image_id']}.png", output)
        if row["image_id"] in qualitative_ids:
            comparison_figure([*outputs.values(), reference], [*outputs, "Reference"],
                              destination / "qualitative" / f"{row['category']}_{row['image_id']}.png")
        if index % 20 == 0:
            print(f"Evaluated {index}/{len(test)} test images")
    write_table(destination / "per_image.csv", results)
    write_table(destination / "overall.csv", summarize(results, False))
    write_table(destination / "per_category.csv", summarize(results, True))
    write_json(destination / "metadata.json", {"config": config, "split_digest": split_digest(rows),
               "checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint),
               "official_weights": args.official_weights,
               "official_sha256": file_hash(args.official_weights) if args.official_weights else None,
               "smoke_only": is_smoke, "methods": methods, "device": str(device), "data_range": 1.0,
               "std_ddof": 0, "resolution": [size, size], "color_space": "RGB, encoded sRGB values",
               "timing": "Batch 1; includes tensor conversion, device transfers and output conversion; excludes decoding, resizing, metrics, saving. Retinex on CPU; networks on selected device."})
    print(f"Saved metrics and comparisons to {destination}")


if __name__ == "__main__":
    parser = common_parser(__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--official-weights")
    parser.add_argument("--allow-smoke-checkpoint", action="store_true")
    evaluate(parser.parse_args())
