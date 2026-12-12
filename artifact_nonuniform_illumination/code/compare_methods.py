"""Unified comparison of fixed checkpoints. No training or split generation."""

import argparse
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from baselines import adaptive_msr, msr
from dataset import (CATEGORIES, COLUMNS, read_csv, validate_rows, split_digest,
                     resolve_data_path, load_rgb, to_tensor)
from evaluate import file_hash, summarize
from utils import (get_device, load_checkpoint, load_model, rgb_metrics, save_rgb,
                   seed_everything, tensor_rgb, write_json, write_table, record_environment)
from visualize import comparison_figure, finish, plt, read_table

METHODS = (
    "Original Input", "MSR", "Adaptive MSR", "Official Pretrained Zero-DCE",
    "Original Zero-DCE (Scratch)", "Modified Zero-DCE (Scratch)",
)
SLUGS = dict(zip(METHODS, ("original_input", "msr", "adaptive_msr", "official_pretrained",
                         "original_scratch", "modified_scratch")))
LABELS = dict(zip(METHODS, ("Original Input", "MSR", "Adaptive MSR", "Official Pretrained\nZero-DCE",
                          "Original Zero-DCE\n(Scratch)", "Modified Zero-DCE\n(Scratch)")))
ORIGINAL_RUN = "zero_dce_scratch_seed42_l4"
DESIGNS = {ORIGINAL_RUN: (0.6, 5), "exp_A": (0.35, 5), "exp_B": (0.40, 5),
           "exp_C": (0.35, 1), "exp_D": (0.40, 1)}
COLORS = dict(zip(METHODS, plt.get_cmap("tab10").colors[:6]))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"),
                        help="Read baseline parameters and reproducibility settings; never edited")
    result.add_argument("--project-root", type=Path, default=Path("/content/drive/MyDrive/ECE253_Project"))
    result.add_argument("--dataset-root", type=Path)
    result.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    result.add_argument("--output-name", default="final_comparison")
    result.add_argument("--original-checkpoint", type=Path)
    result.add_argument("--modified-checkpoint", type=Path)
    result.add_argument("--modified-objective", choices=("auto", "phase1_D", "phase2_H1"), default="auto",
                        help="Expected loss objective for --modified-checkpoint (auto accepts Phase 1 D or Phase 2 H1)")
    result.add_argument("--official-weights", type=Path)
    result.add_argument("--image-size", type=int, default=256)
    result.add_argument("--native-resolution", action="store_true",
                        help="Use native dimensions for independent images only")
    result.add_argument("--smoke-test", action="store_true",
                        help="Six validation images and two independent images per set; no test image reads")
    result.add_argument("--skip-independent", action="store_true")
    result.add_argument("--skip-quantitative", action="store_true")
    result.add_argument("--skip-ablation", action="store_true")
    result.add_argument("--overwrite", action="store_true",
                        help="Archive an existing output owned by this script before replacing it")
    return result


def read_fixed_manifests(root, dataset_root):
    """Read-only counterpart of ensure_splits: missing manifests are an error."""
    paths = {s: root / "splits" / f"NUIPUI_{s}.csv" for s in ("splits", "train", "val", "test")}
    manifests = {s: read_csv(p) for s, p in paths.items()}
    master = manifests["splits"]
    # Check structure and leakage without requiring unused train/test pixels.
    validate_rows(master, root, dataset_root, check_files=False)
    canonical = lambda rows: sorted(tuple(r[k] for k in COLUMNS) for r in rows)
    for split in ("train", "val", "test"):
        if canonical(manifests[split]) != canonical([r for r in master if r["split"] == split]):
            raise ValueError(f"Existing {split} CSV conflicts with master; no files were changed")
    return manifests, split_digest(master), {p.name: file_hash(p) for p in paths.values()}


def check_objective(config, exposure, color, context, objective="phase1_D"):
    loss = config.get("loss", {})
    if not math.isclose(float(loss.get("exposure_target", float("nan"))), exposure, abs_tol=1e-8):
        raise ValueError(f"{context}: exposure target must be {exposure}; got {loss}")
    if loss.get("exposure_patch") != 16 or loss.get("exposure_mode", "original") != "original":
        raise ValueError(f"{context}: expected exposure patch 16 and original exposure_mode; got {loss}")
    weights = loss.get("weights")
    expected_d = {"spatial": 1.0, "exposure": 10.0, "color": float(color), "smoothness": 200.0}
    expected_h1 = {"spatial": 1.0, "exposure": 10.0, "color": 0.0, "smoothness": 200.0, "chroma": 1.0}
    if objective == "phase1_D":
        valid = (weights == expected_d)
    elif objective == "phase2_H1":
        valid = (weights == expected_h1)
    elif objective == "auto":
        valid = (weights == expected_d) or (weights == expected_h1)
    else:
        raise ValueError(f"Unknown objective: {objective}")
    if not valid:
        raise ValueError(f"{context}: unexpected weights for objective={objective}: {weights}")


def verified_scratch(path, device, digest, exposure, color, smoke, objective="phase1_D"):
    state = load_checkpoint(path)
    if state.get("initialization", {}).get("mode") != "scratch" or state["initialization"].get("pretrained_path"):
        raise ValueError(f"{path}: missing or invalid scratch initialization provenance")
    if state.get("split_digest") != digest:
        raise ValueError(f"{path}: checkpoint split hash does not match existing manifests")
    config = state.get("config", {})
    if config.get("smoke_test", False) and not smoke:
        raise ValueError(f"{path}: smoke checkpoint cannot be used for formal comparison")
    check_objective(config, exposure, color, str(path), objective=objective)
    model = load_model(path, device)  # Strict state-dict loading and parameter-count check.
    return model, {"path": str(path.resolve()), "sha256": file_hash(path),
                   "epoch": state.get("epoch"), "initialization": state["initialization"],
                   "split_digest": state["split_digest"], "config": config,
                   "validation_best_psnr": state.get("best_score"), "parameters": 79416}


def load_methods(args, digest, device):
    original = args.original_checkpoint or args.project_root / "checkpoints" / ORIGINAL_RUN / "best.pth"
    modified = args.modified_checkpoint or args.project_root / "checkpoints/exp_D/best.pth"
    official = args.official_weights or args.project_root / "checkpoints/official/Epoch99.pth"
    models, info = {}, {}
    models[METHODS[4]], info[METHODS[4]] = verified_scratch(
        original, device, digest, .6, 5, args.smoke_test, objective="phase1_D"
    )
    models[METHODS[5]], info[METHODS[5]] = verified_scratch(
        modified, device, digest, .4, 1, args.smoke_test, objective=args.modified_objective
    )
    omissions = []
    if official.is_file():
        payload = load_checkpoint(official)
        if "initialization" in payload:
            raise ValueError("Official weights must be the official raw state dictionary, not a local training checkpoint")
        models[METHODS[3]] = load_model(official, device)
        info[METHODS[3]] = {"path": str(official.resolve()), "sha256": file_hash(official),
                            "parameters": 79416, "provenance": "User-supplied official weights; origin not cryptographically certified"}
    elif args.official_weights is not None:
        raise FileNotFoundError(f"Explicit official weights path does not exist: {official}")
    else:
        omissions.append({"method": METHODS[3], "reason": f"Default official weights unavailable: {official}"})
        print(f"OMITTED: {METHODS[3]} ({official} missing). No random substitution.")
    names = [name for name in METHODS if name != METHODS[3] or name in models]
    return models, names, info, omissions


def prepare_output(args):
    name = args.output_name
    if not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
        raise ValueError("--output-name must be a single directory name")
    if args.smoke_test and not name.endswith("_smoke"):
        name += "_smoke"
    if (args.project_root / "logs" / name).exists() or (args.project_root / "checkpoints" / name).exists():
        raise ValueError("Output name belongs to an existing experiment; use a new comparison name")
    output = args.project_root / "results" / name
    if output.is_symlink():
        raise ValueError("Refusing to write through a symlinked output directory")
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Output is nonempty: {output}; use a new name or --overwrite")
        import json
        metadata = output / "metadata.json"
        if not metadata.is_file() or json.loads(metadata.read_text()).get("producer") != "compare_methods.py":
            raise ValueError("--overwrite only accepts this script's output; previous experiment results are protected")
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = output.with_name(output.name + ".backup_" + suffix)
        output.rename(backup)
        print(f"Archived previous comparison to {backup}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir()
    return output


class Runner:
    """Identical batch-one execution and timing for quantitative/independent images."""
    def __init__(self, models, names, baseline_config, device):
        self.models, self.names, self.baseline_config, self.device = models, names, baseline_config, device
        self.warmed_shapes = set()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def run(self, image):
        if image.shape not in self.warmed_shapes:
            warm = to_tensor(image).unsqueeze(0).to(self.device)
            for model in self.models.values():
                for _ in range(3):
                    model(warm)
            msr(image, self.baseline_config)
            adaptive_msr(image, self.baseline_config)
            self.sync()
            self.warmed_shapes.add(image.shape)
        outputs, timings = {}, {}
        for method in self.names:
            self.sync()
            began = time.perf_counter()
            if method == METHODS[0]:
                enhanced = image.copy()
            elif method == METHODS[1]:
                enhanced = msr(image, self.baseline_config)
            elif method == METHODS[2]:
                enhanced = adaptive_msr(image, self.baseline_config)
            else:
                tensor = to_tensor(image).unsqueeze(0).to(self.device)
                enhanced = tensor_rgb(self.models[method](tensor)[1][0])
            self.sync()
            timings[method] = (time.perf_counter()-began)*1000
            if enhanced.shape != image.shape or not np.isfinite(enhanced).all():
                raise FloatingPointError(f"Invalid output for {method}")
            outputs[method] = enhanced
        return outputs, timings


def panel(paths, names, context, path, rows, output_root, reference=None):
    """Plot saved RGB PNG pixels; the sidecar CSV identifies exact figure sources."""
    labels = []
    for name in names:
        label = LABELS[name] + "\n" + context
        row = next(r for r in rows if r["method"] == name)
        if "psnr" in row:
            label += f"\nPSNR {row['psnr']:.2f} dB | SSIM {row['ssim']:.3f}"
        labels.append(label)
    images = [load_rgb(paths[name]) for name in names]
    sources = [{**row, "path_base": "comparison_root",
                "figure_source_png": paths[row["method"]].relative_to(output_root).as_posix()} for row in rows]
    if reference is not None:
        images.append(load_rgb(reference))
        labels.append("Reference Image\n" + context)
        for row in sources:
            row["reference_png"] = reference.relative_to(output_root).as_posix()
    comparison_figure(images, labels, path)
    write_table(path.with_suffix(".csv"), sources)


def test_charts(overall, categories, directory, title):
    for metric, unit in (("psnr", "PSNR (dB)"), ("ssim", "SSIM")):
        fig, ax = plt.subplots(figsize=(12, 5))
        means = np.array([r[f"{metric}_mean"] for r in overall])
        errors = [float(r[f"{metric}_std"] or "nan") for r in overall]
        bars = ax.bar(range(len(overall)), np.where(np.isfinite(means), means, 0), yerr=errors,
                      color=[COLORS[r["method"]] for r in overall], capsize=4)
        for bar, value in zip(bars, means):
            ax.annotate(f"{value:.3f}" if metric == "ssim" else f"{value:.2f}",
                        (bar.get_x()+bar.get_width()/2, bar.get_height()), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks(range(len(overall)), [LABELS[r["method"]] for r in overall], fontsize=9)
        ax.set(ylabel=unit, title=f"{title}: mean ± population SD")
        ax.margins(y=.2)
        finish(fig, directory / f"overall_{metric}.png")
        write_table(directory / f"overall_{metric}.csv", overall)
        fig, ax = plt.subplots(figsize=(12, 5))
        for method in [r["method"] for r in overall]:
            selected = [r for r in categories if r["method"] == method]
            ax.errorbar([r["category"] for r in selected], [r[f"{metric}_mean"] for r in selected],
                        yerr=[float(r[f"{metric}_std"] or "nan") for r in selected],
                        marker="o", capsize=3, color=COLORS[method], label=method)
        ax.set(xlabel="Illumination category", ylabel=unit, title=f"{title}: per-category mean ± population SD")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=9)
        finish(fig, directory / f"per_category_{metric}.png")
        write_table(directory / f"per_category_{metric}.csv", categories)


def quantitative(args, manifests, runner, output):
    split = "val" if args.smoke_test else "test"
    selected = sorted(manifests[split], key=lambda r: int(r["image_id"]))
    example_ids = {next(r["image_id"] for r in selected if r["category"] == c) for c in CATEGORIES}
    if args.smoke_test:
        selected = [r for r in selected if r["image_id"] in example_ids]
    records = []
    for index, row in enumerate(selected, 1):
        image = load_rgb(resolve_data_path(row["input_path"], args.project_root, args.dataset_root), args.image_size)
        reference = load_rgb(resolve_data_path(row["reference_path"], args.project_root, args.dataset_root), args.image_size)
        outputs, timings = runner.run(image)
        image_rows, paths = [], {}
        for method, enhanced in outputs.items():
            record = {"image_id": row["image_id"], "category": row["category"], "split": split,
                      "method": method, **rgb_metrics(enhanced, reference), "inference_ms": timings[method]}
            records.append(record)
            image_rows.append(record)
            paths[method] = output / "nuipui/enhanced" / SLUGS[method] / row["category"] / f"{row['image_id']}.png"
            save_rgb(paths[method], enhanced)
        if row["image_id"] in example_ids:
            reference_path = output / "nuipui/references" / row["category"] / f"{row['image_id']}.png"
            save_rgb(reference_path, reference)
            path = output / "nuipui/comparisons" / f"{row['category']}_{row['image_id']}.png"
            context = f"{row['category']} | ID {row['image_id']}" + (" | VAL SMOKE" if args.smoke_test else "")
            panel(paths, runner.names, context, path, image_rows, output, reference_path)
            for source in (path, path.with_suffix(".csv")):
                shutil.copy2(source, output / "figures" / ("nuipui_"+source.name))
        if index % 20 == 0 or index == len(selected):
            print(f"NUIPUI {split}: {index}/{len(selected)} images")
    overall, categories = summarize(records, False), summarize(records, True)
    for name, data in (("per_image", records), ("overall", overall), ("per_category", categories)):
        write_table(output / "quantitative" / f"{name}.csv", data)
    gains = []
    for scope, table in (("overall", overall), ("category", categories)):
        for base in table:
            if base["method"] == METHODS[5]:
                continue
            modified = next(r for r in table if r["method"] == METHODS[5] and r["category"] == base["category"])
            delta = {metric: modified[f"{metric}_mean"]-base[f"{metric}_mean"] for metric in ("psnr", "ssim")}
            gains.append({"scope": scope, "category": base["category"], "baseline": base["method"],
                          "modified_method": METHODS[5], "psnr_gain_db": delta["psnr"] if not math.isnan(delta["psnr"]) else "",
                          "ssim_gain": delta["ssim"]})
    write_table(output / "quantitative/improvements.csv", gains)
    title = "VALIDATION SMOKE" if args.smoke_test else "NUIPUI test (120 images)"
    test_charts(overall, categories, output / "figures", f"{title}, {args.image_size} x {args.image_size}")
    for row in gains:
        if row["scope"] == "overall":
            print(f"Modified minus {row['baseline']}: PSNR {row['psnr_gain_db']} dB; SSIM {row['ssim_gain']:+.5f}")
    return {"split": split, "count": len(selected), "examples": sorted(example_ids, key=int)}


def independent(args, runner, output):
    root = args.dataset_root or args.project_root / "datasets"
    groups = {}
    for name, expected in (("our_dataset", 25), ("our_dataset_2", 33)):
        files = sorted(p for p in (root / name).rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"})
        if len(files) != expected:
            raise ValueError(f"Expected {expected} JPG/JPEG files in {root/name}; found {len(files)}")
        groups[name] = files[:2] if args.smoke_test else files
    all_rows = []
    for name, files in groups.items():
        for index, source in enumerate(files):
            image = load_rgb(source, None if args.native_resolution else args.image_size)
            enhanced, timings = runner.run(image)
            relative = source.relative_to(root / name)
            filename = relative.with_name(relative.name + ".png")
            paths, rows = {}, []
            for method in runner.names:
                paths[method] = output / "independent" / name / "enhanced" / SLUGS[method] / filename
                save_rgb(paths[method], enhanced[method])
                rows.append({"dataset": name, "filename": relative.as_posix(), "method": method,
                             "height": image.shape[0], "width": image.shape[1], "inference_ms": timings[method]})
            all_rows.extend(rows)
            path = output / "independent" / name / "comparisons" / filename
            panel(paths, runner.names, name + "\n" + relative.as_posix(), path, rows, output)
            if index < 3:
                representative = output / "figures" / name
                representative.mkdir(exist_ok=True)
                for artifact in (path, path.with_suffix(".csv")):
                    shutil.copy2(artifact, representative / f"{index+1:02d}_{artifact.name}")
        print(f"Independent {name}: {len(files)} images, {len(runner.names)} methods; no reference metrics")
    write_table(output / "independent/inference_times.csv", all_rows)
    return {name: len(files) for name, files in groups.items()}


def read_ablation(root, checkpoints):
    histories, configs, provenance = {}, {}, {}
    for run, (exposure, color) in DESIGNS.items():
        path = root / "logs" / run / "history.csv"
        history = read_table(path)
        rows = []
        for row in history:
            epoch = float(row["epoch"])
            values = {key: float(row[key]) for key in ("val_psnr", "val_ssim")}
            if not epoch.is_integer() or not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"Invalid validation record in {path}")
            rows.append({"run": run, "epoch": int(epoch), **values})
        rows.sort(key=lambda r: r["epoch"])
        required = 60 if run == "exp_D" else 20
        if len(rows) < required or [r["epoch"] for r in rows] != list(range(1, len(rows)+1)):
            raise ValueError(f"{path}: need contiguous epochs from 1, at least {required}")
        if run == ORIGINAL_RUN:
            config = checkpoints[METHODS[4]]["config"]
            config_source = "original checkpoint"
        elif run == "exp_D":
            mod_cfg = checkpoints[METHODS[5]]["config"]
            is_d = mod_cfg.get("loss", {}).get("weights", {}).get("color") == 1
            config = mod_cfg if is_d else None
            config_source = "modified checkpoint" if is_d else "phase1 ablation log config"
        else:
            config = None
            config_source = "user-specified ablation design (saved configuration unavailable)"
        config_path = path.with_name("config.yaml")
        if config_path.is_file():
            saved_config = yaml.safe_load(config_path.read_text())
            check_objective(saved_config, exposure, color, str(config_path))
            config = saved_config
            config_source = str(config_path)
        if config is not None:
            check_objective(config, exposure, color, run)
        histories[run] = rows
        configs[run] = {"exposure_target": exposure, "color_weight": color, "config_source": config_source}
        provenance[run] = {"path": str(path), "sha256": file_hash(path),
                           "config_sha256": file_hash(config_path) if config_path.is_file() else None,
                           "epochs_available": len(rows)}
    return histories, configs, provenance


def validation_curves(rows, path, title, metric, limits=None):
    fig, ax = plt.subplots(figsize=(10, 5))
    for run in DESIGNS:
        selected = [r for r in rows if r["run"] == run]
        if not selected:
            continue
        label = "Original scratch" if run == ORIGINAL_RUN else "Modified scratch (D)" if run == "exp_D" else run
        ax.plot([r["epoch"] for r in selected], [r[metric] for r in selected], label=label)
    ax.set(xlabel="Epoch", ylabel="Validation " + ("PSNR (dB)" if metric == "val_psnr" else "SSIM"), title=title)
    if limits:
        ax.set_xlim(*limits)
    ax.legend()
    ax.grid(alpha=.2)
    finish(fig, path)
    write_table(path.with_suffix(".csv"), rows)


def ablation(data, output, smoke=False):
    histories, configs, provenance = data
    directory = output / "ablation"
    directory.mkdir()
    prefix = "SMOKE / " if smoke else ""
    first20 = [r for rows in histories.values() for r in rows[:20]]
    write_table(directory / "validation_first20.csv", first20)
    summary = []
    for run, rows in histories.items():
        best20 = max(rows[:20], key=lambda r: r["val_psnr"])
        best_all = max(rows, key=lambda r: r["val_psnr"])
        summary.append({"run": run, **configs[run], "epochs_available": len(rows),
                        "first20_best_epoch": best20["epoch"], "first20_best_val_psnr": best20["val_psnr"],
                        "first20_corresponding_val_ssim": best20["val_ssim"],
                        "full_best_epoch": best_all["epoch"], "full_best_val_psnr": best_all["val_psnr"],
                        "full_corresponding_val_ssim": best_all["val_ssim"],
                        "final_val_psnr": rows[-1]["val_psnr"], "final_val_ssim": rows[-1]["val_ssim"]})
        write_table(directory / f"{run}_validation.csv", rows)
    write_table(directory / "ablation_table.csv", summary)
    for metric in ("val_psnr", "val_ssim"):
        validation_curves(first20, directory / f"first20_{metric}.png",
                          prefix + "Validation ablation: equal 20-epoch budget", metric, (1, 20))
        convergence = histories[ORIGINAL_RUN] + histories["exp_D"]
        validation_curves(convergence, directory / f"original_vs_modified_{metric}.png",
                          prefix + "Validation convergence: full recorded runs (unequal budgets)", metric)
        validation_curves(histories["exp_D"][:60], directory / f"exp_D_60_{metric}.png",
                          prefix + "Experiment D: validation behavior through epoch 60", metric, (1, 60))
    for scope, key in (("first20", "first20_best_val_psnr"), ("full", "full_best_val_psnr")):
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = [("Original" if r["run"] == ORIGINAL_RUN else r["run"]) +
                  (f"\n{r['epochs_available']} epochs" if scope == "full" else "\n20 epochs") for r in summary]
        bars = ax.bar(labels, [r[key] for r in summary], color=plt.get_cmap("tab10").colors[:5])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set(ylabel="Best validation PSNR (dB)", title=prefix +
               ("Equal-budget ablation: first 20 epochs" if scope == "first20" else "Best recorded validation PSNR: unequal training budgets"))
        ax.margins(y=.15)
        finish(fig, directory / f"best_validation_{scope}.png")
        write_table(directory / f"best_validation_{scope}.csv", summary)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.axis("off")
    cells = [["Original" if r["run"] == ORIGINAL_RUN else r["run"], f"{r['exposure_target']:.2f}",
              str(r["color_weight"]), f"{r['first20_best_val_psnr']:.4f}",
              str(r["first20_best_epoch"])] for r in summary]
    table = ax.table(cellText=cells, colLabels=["Run", "Exposure target", "Color weight", "Best val PSNR\n(first 20 epochs)", "Best epoch\n(first 20)"],
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2)
    ax.set_title(prefix + "Validation ablation design and equal-budget results", pad=20)
    finish(fig, directory / "ablation_table.png")
    d = histories["exp_D"][:60]
    best20 = max(d[:20], key=lambda r: r["val_psnr"])
    best60 = max(d, key=lambda r: r["val_psnr"])
    extended = {"scope": "validation only", "epoch_budget": 60, "best_first20": best20,
                "best_first60": best60, "epoch60": d[-1],
                "best_psnr_gain_over_first20_db": best60["val_psnr"]-best20["val_psnr"],
                "selection_rule": "highest validation PSNR; SSIM corresponds to that same epoch"}
    write_json(directory / "exp_D_extended_summary.json", extended)
    write_json(directory / "log_sources.json", provenance)
    for path in directory.glob("*.png"):
        destination = output / "figures" / "ablation"
        destination.mkdir(exist_ok=True)
        shutil.copy2(path, destination / path.name)
        shutil.copy2(path.with_suffix(".csv"), destination / path.with_suffix(".csv").name)
    return extended


def main(args=None):
    args = parser().parse_args(args)
    if args.image_size < 7:
        raise ValueError("--image-size must be at least 7; native sizing is independent-only")
    if args.skip_quantitative and args.skip_independent and args.skip_ablation:
        raise ValueError("All comparison stages were skipped")
    config = yaml.safe_load(args.config.read_text())
    seed_everything(config["seed"], config["deterministic"])
    device = get_device(args.device)
    manifests, digest, manifest_hashes = read_fixed_manifests(args.project_root, args.dataset_root)
    models, names, checkpoint_info, omissions = load_methods(args, digest, device)
    ablation_data = None if args.skip_ablation else read_ablation(args.project_root, checkpoint_info)
    output = prepare_output(args)
    metadata = {"producer": "compare_methods.py", "status": "running", "smoke_only": args.smoke_test,
                "created_utc": datetime.now(timezone.utc).isoformat(), "methods": names,
                "method_directories": {name: SLUGS[name] for name in names}, "omitted_methods": omissions,
                "checkpoints": checkpoint_info, "split_digest": digest, "manifest_sha256": manifest_hashes,
                "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "source_sha256": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
                "baseline_config": config["baselines"], "config_sha256": file_hash(args.config),
                "device": str(device), "torch_threads": torch.get_num_threads(),
                "preprocessing": {"rgb": True, "exif_correction": True, "resize": "PIL bilinear square",
                                  "size": args.image_size, "dtype": "float32", "range": [0, 1],
                                  "independent_native": args.native_resolution},
                "metrics": {"data_range": 1.0, "std_ddof": 0, "quantization": "Metrics before PNG rounding",
                            "psnr": "RGB MSE", "ssim": "RGB average, 7x7 uniform window, sample covariance",
                            "exact_matches": "Infinite PSNR retained; undefined dispersion/gains left empty"},
                "timing": "Batch 1 float32; 3 neural warmups per shape, one per Retinex method. CUDA synchronization before/after each timed call. Includes array/tensor conversion and transfers. Excludes warmup, file I/O, resize, metrics, plots. MSR and Adaptive MSR on CPU, networks on selected device, Original is a copy. Single observation per image, not hardware-normalized.",
                "example_selection": "Lowest numeric ID in each LD category; first three lexicographic filenames per independent dataset. No metric-based selection.",
                "skipped": {"quantitative": args.skip_quantitative, "independent": args.skip_independent,
                            "ablation": args.skip_ablation}, "completed_stages": []}
    write_json(output / "metadata.json", metadata)
    try:
        record_environment(output)
        runner = Runner(models, names, config["baselines"], device)
        if not args.skip_quantitative:
            metadata["nuipui"] = quantitative(args, manifests, runner, output)
            metadata["completed_stages"].append("quantitative")
        if not args.skip_independent:
            metadata["independent_counts"] = independent(args, runner, output)
            metadata["completed_stages"].append("independent")
        if ablation_data is not None:
            metadata["ablation_extended_D"] = ablation(ablation_data, output, args.smoke_test)
            metadata["completed_stages"].append("ablation")
        metadata["status"] = "complete"
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "metadata.json", metadata)
    print(f"{'VALIDATION SMOKE ONLY' if args.smoke_test else 'Comparison complete'}: {output}")
    return output


if __name__ == "__main__":
    main()
