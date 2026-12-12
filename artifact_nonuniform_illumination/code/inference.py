"""Independent real-world tests: separate directories, no reference metrics."""

import time
from pathlib import Path

import torch

from dataset import load_rgb, to_tensor
from utils import (common_parser, get_device, load_config, load_model, save_rgb,
                   tensor_rgb, write_json, write_table)
from visualize import comparison_figure


def inference(args):
    config = load_config(args)
    device = get_device(config["device"])
    root = Path(config["project_root"])
    dataset_root = Path(config["dataset_root"]) if config["dataset_root"] else root / "datasets"
    checkpoint = Path(args.checkpoint) if args.checkpoint else root / "checkpoints" / config["run_name"] / "best.pth"
    model = load_model(checkpoint, device)
    size = config["evaluation"]["image_size"] if args.image_size is None else args.image_size
    if size < 0:
        raise ValueError("--image-size must be 0 (native) or a positive integer")
    groups = {}
    for name, expected in (("our_dataset", 25), ("our_dataset_2", 33)):
        paths = sorted(p for p in (dataset_root / name).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"})
        if len(paths) != expected:
            raise ValueError(f"Expected {expected} JPG images in {dataset_root/name}, found {len(paths)}")
        groups[name] = paths
    destination = root / "results" / config["run_name"] / "independent"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Inference output already exists: {destination}; use a new --run-name")
    timing = []
    with torch.inference_mode():
        for name, paths in groups.items():
            for path in paths:
                original = load_rgb(path, size or None)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                began = time.perf_counter()
                _, enhanced, _ = model(to_tensor(original).unsqueeze(0).to(device))
                output = tensor_rgb(enhanced[0])
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = (time.perf_counter()-began)*1000
                relative = path.relative_to(dataset_root / name)
                # Keep original extension in the PNG name to avoid .jpg/.jpeg collisions.
                filename = relative.with_name(relative.name + ".png")
                save_rgb(destination / name / "enhanced" / filename, output)
                comparison_figure([original, output], ["Original", "Zero-DCE"],
                                  destination / name / "comparisons" / filename)
                timing.append({"dataset": name, "filename": relative.as_posix(), "inference_ms": elapsed,
                               "height": output.shape[0], "width": output.shape[1]})
            print(f"Processed {len(paths)} images from {name}")
    write_table(destination / "inference_times.csv", timing)
    write_json(destination / "metadata.json", {"checkpoint": str(checkpoint), "image_size": size,
               "device": str(device), "reference_metrics": "Not computed: no clean references",
               "timing": "Includes first-call overhead, transfers and conversion; excludes file I/O and figures"})


if __name__ == "__main__":
    parser = common_parser(__doc__)
    parser.add_argument("--checkpoint")
    parser.add_argument("--image-size", type=int, help="Square size; 0 preserves native resolution")
    inference(parser.parse_args())
