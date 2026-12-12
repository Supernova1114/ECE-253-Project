"""Export presentation figures at 300 DPI from saved numerical CSV data."""

import csv
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ece253-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import common_parser, load_config

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def comparison_figure(images, labels, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(images), figsize=(3.2*len(images), 3.5), squeeze=False)
    for axis, image, label in zip(axes[0], images, labels):
        axis.imshow(np.clip(image, 0, 1))
        axis.set_title(label)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def read_table(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def visualize(args):
    config = load_config(args)
    root = Path(config["project_root"])
    results = root / "results" / config["run_name"]
    destination = results / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    source_data = destination / "data"
    source_data.mkdir(exist_ok=True)
    history = root / "logs" / config["run_name"] / "history.csv"
    if history.exists():
        rows = read_table(history)
        shutil.copy2(history, source_data / "history.csv")
        epochs = [int(r["epoch"]) for r in rows]
        fig, axis = plt.subplots(figsize=(7, 4))
        for split in ("train", "val"):
            axis.plot(epochs, [float(r[f"{split}_total"]) for r in rows], label=split)
        axis.set(xlabel="Epoch", ylabel="Weighted non-reference loss")
        axis.legend()
        finish(fig, destination / "total_loss.png")
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for axis, name in zip(axes.flat, ("spatial", "exposure", "color", "smoothness")):
            for split in ("train", "val"):
                axis.plot(epochs, [float(r[f"{split}_{name}"]) for r in rows], label=split)
            axis.set(title=name.capitalize(), xlabel="Epoch", ylabel="Unweighted loss")
            axis.legend()
        finish(fig, destination / "loss_components.png")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for axis, metric in zip(axes, ("psnr", "ssim")):
            axis.plot(epochs, [float(r[f"val_{metric}"]) for r in rows])
            axis.set(xlabel="Epoch", ylabel=f"Validation {metric.upper()}")
        finish(fig, destination / "validation_metrics.png")
    else:
        print(f"Training curves skipped: {history} missing")
    evaluation = results / ("evaluation_smoke" if args.smoke_results else "evaluation")
    if (evaluation / "overall.csv").exists():
        overall = read_table(evaluation / "overall.csv")
        categories = read_table(evaluation / "per_category.csv")
        for filename in ("overall.csv", "per_category.csv", "per_image.csv", "metadata.json"):
            shutil.copy2(evaluation / filename, source_data / filename)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for axis, metric in zip(axes, ("psnr", "ssim")):
            means = [float(r[f"{metric}_mean"]) for r in overall]
            errors = [float(r[f"{metric}_std"] or "nan") for r in overall]
            axis.bar(np.arange(len(overall)), means, yerr=errors, capsize=4)
            axis.set_xticks(np.arange(len(overall)), [r["method"] for r in overall], rotation=25, ha="right")
            axis.set(ylabel=metric.upper(), title="Mean ± population SD (120 test images)")
        finish(fig, destination / "overall_metrics.png")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for axis, metric in zip(axes, ("psnr", "ssim")):
            for method in dict.fromkeys(r["method"] for r in categories):
                selected = [r for r in categories if r["method"] == method]
                axis.errorbar([r["category"] for r in selected],
                              [float(r[f"{metric}_mean"]) for r in selected],
                              yerr=[float(r[f"{metric}_std"] or "nan") for r in selected],
                              marker="o", capsize=3, label=method)
            axis.set(ylabel=metric.upper(), xlabel="Illumination category")
            axis.legend(fontsize=8)
        finish(fig, destination / "per_category_metrics.png")
        if (evaluation / "qualitative").exists():
            shutil.copytree(evaluation / "qualitative", destination / "qualitative", dirs_exist_ok=True)
    else:
        print(f"Metric charts skipped: {evaluation}/overall.csv missing")
    independent = results / "independent"
    for name in ("our_dataset", "our_dataset_2"):
        if (independent / name / "comparisons").exists():
            shutil.copytree(independent / name / "comparisons", destination / name, dirs_exist_ok=True)
    if (independent / "inference_times.csv").exists():
        shutil.copy2(independent / "inference_times.csv", source_data / "independent_inference_times.csv")
    print(f"Figures: {destination}; numerical data: {source_data}")


if __name__ == "__main__":
    parser = common_parser(__doc__)
    parser.add_argument("--smoke-results", action="store_true")
    visualize(parser.parse_args())
