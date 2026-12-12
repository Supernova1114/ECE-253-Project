"""Validation brightness diagnostics and read-only cross-split reference audit."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from compare_methods import ORIGINAL_RUN, read_fixed_manifests
from dataset import load_rgb, resolve_data_path, to_tensor
from utils import get_device, load_checkpoint, load_model, tensor_rgb, write_table

ROOT = Path(__file__).resolve().parent.parent
BLACK, SATURATION = 0.05, 0.95


def brightness_rows(image, patch, identity):
    height, width, _ = image.shape
    gray = image.mean(axis=2)
    means = image.mean(axis=(0, 1), dtype=np.float64)
    rows, cols = height // patch, width // patch
    patches = gray[:rows*patch, :cols*patch].reshape(rows, patch, cols, patch).mean(axis=(1, 3))
    summary = {
        **identity, "mean_r": means[0], "mean_g": means[1], "mean_b": means[2],
        "mean_brightness": gray.mean(dtype=np.float64),
        "near_black_ratio": (gray <= BLACK).mean(),
        "near_saturation_ratio": (image.max(axis=2) >= SATURATION).mean(),
        "patch_count": patches.size, "patch_mean": patches.mean(), "patch_std": patches.std(),
    }
    for percentile, value in zip((5, 25, 50, 75, 95), np.percentile(patches, [5, 25, 50, 75, 95])):
        summary[f"patch_p{percentile:02d}"] = value
    patch_rows = [{**identity, "patch_row": r, "patch_col": c, "brightness": value}
                  for (r, c), value in np.ndenumerate(patches)]
    return summary, patch_rows


@torch.inference_mode()
def diagnose_validation(args, validation, models, device, output):
    summaries, patch_data = [], []
    for row in sorted(validation, key=lambda r: int(r["image_id"])):
        def read(key):
            path = resolve_data_path(row[key], args.project_root, args.dataset_root)
            return load_rgb(path, args.image_size)

        original, reference = read("input_path"), read("reference_path")
        tensor = to_tensor(original).unsqueeze(0).to(device)
        images = {"Input": original, "Reference": reference}
        for label, model in models.items():
            images[label] = tensor_rgb(model(tensor)[1][0])
        for label, rgb in images.items():
            identity = {"image_id": row["image_id"], "category": row["category"], "variant": label}
            summary, patches = brightness_rows(rgb, args.patch_size, identity)
            summaries.append(summary)
            patch_data.extend(patches)
    write_table(output / "validation_per_image.csv", summaries)
    write_table(output / "validation_patch_brightness.csv", patch_data)
    detail = {}
    for row in summaries:
        for scope in ("overall", row["category"]):
            detail.setdefault((scope, row["variant"]), []).append(row)
    keys = [k for k in summaries[0] if k not in {"image_id", "category", "variant", "patch_count"}]
    aggregate = [{"category": category, "variant": variant, "image_count": len(group),
                  **{key: np.mean([row[key] for row in group]) for key in keys}}
                 for (category, variant), group in detail.items()]
    write_table(output / "validation_summary.csv", aggregate)


def reference_fingerprint(path):
    bytes_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        pixel_hash = hashlib.sha256(f"{image.width}x{image.height}:".encode())
        pixel_hash.update(image.tobytes())
        gray = image.convert("L")
        gradient = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR))
        differences = gradient[:, 1:] > gradient[:, :-1]
        dhash = int.from_bytes(np.packbits(differences).tobytes(), "big")
        thumbnail = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR),
                               dtype=np.float32) / 255
    return bytes_hash, pixel_hash.hexdigest(), dhash, thumbnail


def audit_duplicates(args, rows, output):
    import csv

    fingerprints = []
    for row in rows:
        path = resolve_data_path(row["reference_path"], args.project_root, args.dataset_root)
        fingerprints.append((row, reference_fingerprint(path)))
    matches = []
    for (first, a), (second, b) in combinations(fingerprints, 2):
        if first["split"] == second["split"]:
            continue
        distance = (a[2] ^ b[2]).bit_count()
        exact = a[0] == b[0] or a[1] == b[1]
        if not exact and distance > args.hash_distance:
            continue
        mae = float(np.abs(a[3] - b[3]).mean())
        if not exact and mae > args.thumbnail_mae:
            continue
        kind = "exact_file" if a[0] == b[0] else "exact_rgb" if exact else "near_candidate"
        matches.append((kind, first["split"], first["image_id"], first["reference_path"],
                        second["split"], second["image_id"], second["reference_path"], distance, mae))
    with (output / "reference_duplicate_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("match_type", "split_a", "image_id_a", "reference_path_a", "split_b",
                         "image_id_b", "reference_path_b", "dhash_distance", "thumbnail_rgb_mae"))
        writer.writerows(matches)
    print(f"Audited {len(rows)} references. Cross-split pairs for manual review: {len(matches)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-name", default="phase2_diagnostics")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--official-weights", type=Path)
    parser.add_argument("--original-best", type=Path)
    parser.add_argument("--original-final", type=Path)
    parser.add_argument("--modified", type=Path)
    parser.add_argument("--skip-duplicates", action="store_true")
    parser.add_argument("--duplicates-only", action="store_true")
    parser.add_argument("--hash-distance", type=int, default=5)
    parser.add_argument("--thumbnail-mae", type=float, default=0.06)
    args = parser.parse_args()
    if not 1 <= args.patch_size <= args.image_size:
        parser.error("Require 1 <= patch-size <= image-size")
    if not 0 <= args.hash_distance <= 64 or not 0 <= args.thumbnail_mae <= 1:
        parser.error("Invalid near-duplicate threshold")
    if args.duplicates_only and args.skip_duplicates:
        parser.error("Select at least one diagnostic")
    name = args.output_name
    if not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
        parser.error("output-name must be a single directory name")
    root = args.project_root
    output = root / "results" / name
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    manifests, digest, _ = read_fixed_manifests(root, args.dataset_root)
    checkpoints = root / "checkpoints"
    sources = [
        ("Official Pretrained Zero-DCE", args.official_weights or checkpoints / "official/Epoch99.pth", True, args.official_weights is not None),
        ("Original Scratch Best", args.original_best or checkpoints / ORIGINAL_RUN / "best.pth", False, args.original_best is not None),
        ("Original Scratch Final", args.original_final or checkpoints / ORIGINAL_RUN / "last.pth", False, args.original_final is not None),
        ("Modified Zero-DCE", args.modified or checkpoints / "exp_D/best.pth", False, args.modified is not None),
    ]
    models, source_rows = {}, []
    if not args.duplicates_only:
        device = get_device(args.device)
        for label, path, official, explicit in sources:
            epoch = ""
            if not path.is_file() and not explicit and (official or label == "Original Scratch Final"):
                print(f"Omitted {label}. Weights unavailable at {path}")
                source_rows.append({"variant": label, "checkpoint": str(path), "epoch": epoch,
                                    "status": "omitted_missing_weights"})
                continue
            if not official:
                state = load_checkpoint(path)
                if state.get("split_digest") != digest or state.get("initialization", {}).get("mode") != "scratch":
                    raise ValueError(f"Checkpoint split or scratch provenance mismatch: {path}")
                epoch = state.get("epoch", "")
            models[label] = load_model(path, device)
            source_rows.append({"variant": label, "checkpoint": str(path), "epoch": epoch, "status": "loaded"})
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "settings.csv", [{
        "split_digest": digest, "validation_image_size": args.image_size, "patch_size": args.patch_size,
        "near_black_threshold": BLACK, "near_saturation_threshold": SATURATION,
        "max_dhash_distance": args.hash_distance, "max_thumbnail_rgb_mae": args.thumbnail_mae,
        "validation_enabled": not args.duplicates_only, "duplicates_enabled": not args.skip_duplicates,
    }])
    if not args.duplicates_only:
        write_table(output / "model_sources.csv", source_rows)
        diagnose_validation(args, manifests["val"], models, device, output)
    if not args.skip_duplicates:
        audit_duplicates(args, manifests["splits"], output)
    print(f"Diagnostics saved to {output}")


if __name__ == "__main__":
    main()
