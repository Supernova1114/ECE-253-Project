"""Batch post-processing CLI for applying high-speed Adaptive MSR to 4608x3456 images.

Supports:
1. Arbitrary ``--input-dir`` -> ``--output-dir`` post-processing (PNG/JPG/JPEG).
2. Direct ``ECE253_Project`` teammate / joint-enhancement directory presets
   (``Ancuti``, ``UIEC2Net``, ``C3HLM``, ``USUIR``) with ``--subset bottle26``
   or ``--subset all``, resume safety, atomic PNG saving, and CSV/JSON timing logs.
3. ``FastComparisonRunner``: drop-in replacement pattern for ``compare_methods.py``
   that reuses ``msr`` inside ``adaptive_msr`` in a single pass and removes
   redundant CPU Retinex warmups.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

_CODE_DIR = str(Path(__file__).resolve().parent)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from fast_adaptive_msr import (
    DEFAULT_BASELINE_CONFIG,
    adaptive_msr_uint8,
    fast_adaptive_msr,
    fast_msr,
    fast_msr_and_adaptive_msr,
    load_rgb_uint8,
    resolve_device,
    save_rgb_png,
    to_float32_rgb,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
BOTTLE26_STEMS = {f"MICR{i:04d}" for i in range(1, 29) if i not in (6, 17)}

TEAMMATE_RELATIVE_DIRS = {
    "Ancuti": "Ancuti_original_2",
    "UIEC2Net": "UIEC2Net_original_2/latest",
    "C3HLM": "Cameron_EnhancedDataset/C3HLM",
    "USUIR": "Cameron_EnhancedDataset/USUIR",
}


class FastComparisonRunner:
    """Comparison runner reusing MSR for Adaptive MSR with zero redundant CPU Retinex warmup."""

    def __init__(self, models: dict, names: list[str], baseline_config: dict, device: torch.device, mode: str = "pyramid"):
        self.models = models
        self.names = names
        self.baseline_config = baseline_config
        self.device = device
        self.mode = mode
        self.warmed_shapes: set[tuple[int, ...]] = set()

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def run(self, image: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        img_f32 = to_float32_rgb(image)
        if img_f32.shape not in self.warmed_shapes:
            if self.models:
                warm = torch.from_numpy(np.ascontiguousarray(img_f32.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
                for model in self.models.values():
                    for _ in range(3):
                        model(warm)
            if self.device.type == "cuda" and ("MSR" in self.names or "Adaptive MSR" in self.names):
                fast_adaptive_msr(img_f32[:64, :64], self.baseline_config, mode=self.mode, device=self.device)
            self.sync()
            self.warmed_shapes.add(img_f32.shape)

        outputs: dict[str, np.ndarray] = {}
        timings: dict[str, float] = {}
        both_retinex = ("MSR" in self.names) and ("Adaptive MSR" in self.names)
        cached_adaptive: tuple[np.ndarray, float] | None = None

        for method in self.names:
            if method == "Adaptive MSR" and cached_adaptive is not None:
                outputs[method], timings[method] = cached_adaptive
                continue
            self.sync()
            began = time.perf_counter()
            if method == "Original Input":
                enhanced = img_f32.copy()
            elif method == "MSR" and both_retinex:
                msr_out, amsr_out = fast_msr_and_adaptive_msr(
                    img_f32, self.baseline_config, mode=self.mode, device=self.device
                )
                self.sync()
                shared_ms = (time.perf_counter() - began) * 1000.0
                outputs["MSR"] = msr_out
                timings["MSR"] = shared_ms
                cached_adaptive = (amsr_out, shared_ms)
                continue
            elif method == "MSR":
                enhanced = fast_msr(img_f32, self.baseline_config, mode=self.mode, device=self.device)
            elif method == "Adaptive MSR":
                enhanced = fast_adaptive_msr(img_f32, self.baseline_config, mode=self.mode, device=self.device)
            else:
                tensor = torch.from_numpy(np.ascontiguousarray(img_f32.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
                enhanced = self.models[method](tensor)[1][0].detach().float().cpu().permute(1, 2, 0).numpy().clip(0.0, 1.0)
            self.sync()
            timings[method] = (time.perf_counter() - began) * 1000.0
            outputs[method] = enhanced
        return outputs, timings


def collect_images(directory: Path, subset: str = "all") -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Input image directory does not exist: {directory}")
    seen_stems: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if subset == "bottle26" and path.stem not in BOTTLE26_STEMS:
                continue
            if path.stem in seen_stems:
                raise ValueError(f"Duplicate stem {path.stem!r} in {directory}: {seen_stems[path.stem]} vs {path}")
            seen_stems[path.stem] = path
    if subset == "bottle26":
        missing = sorted(BOTTLE26_STEMS - set(seen_stems))
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} bottle26 images in {directory}: {missing}")
    return [seen_stems[k] for k in sorted(seen_stems)]


def process_directory(
    input_dir: Path,
    output_dir: Path,
    config: dict,
    *,
    device: torch.device,
    mode: str = "pyramid",
    min_coarse_sigma: float = 5.0,
    subset: str = "all",
    resume: bool = True,
    compress_level: int = 1,
    label: str = "custom",
) -> list[dict]:
    sources = collect_images(input_dir, subset=subset)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Lightweight tiny-patch warmup (avoids costly full-frame warmup)
    warm = np.full((64, 64, 3), 128, dtype=np.uint8)
    adaptive_msr_uint8(warm, config, mode=mode, device=device, min_coarse_sigma=min_coarse_sigma)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    rows: list[dict] = []
    total_algo_s = 0.0
    total_wall_s = 0.0
    computed_count = 0

    for idx, src in enumerate(sources, 1):
        dst = output_dir / f"{src.stem}.png"
        wall_t0 = time.perf_counter()

        if resume and dst.is_file():
            try:
                with Image.open(src) as im_in, Image.open(dst) as im_out:
                    if im_out.size == im_in.size:
                        im_out.verify()
                        rows.append({
                            "group": label,
                            "filename": src.name,
                            "output_png": dst.name,
                            "width": im_in.width,
                            "height": im_in.height,
                            "status": "reused",
                            "decode_ms": 0.0,
                            "enhance_ms": 0.0,
                            "encode_ms": 0.0,
                            "total_ms": (time.perf_counter() - wall_t0) * 1000.0,
                        })
                        print(f"[{label}] {idx:2d}/{len(sources)} {src.name} -> REUSED", flush=True)
                        continue
            except Exception:
                pass

        t_dec0 = time.perf_counter()
        u8_in = load_rgb_uint8(src)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_enh0 = time.perf_counter()
        u8_out = adaptive_msr_uint8(
            u8_in,
            config,
            mode=mode,
            device=device,
            min_coarse_sigma=min_coarse_sigma,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        enhance_ms = (time.perf_counter() - t_enh0) * 1000.0

        t_enc0 = time.perf_counter()
        save_rgb_png(dst, u8_out, compress_level=compress_level)
        encode_ms = (time.perf_counter() - t_enc0) * 1000.0
        total_ms = (time.perf_counter() - wall_t0) * 1000.0

        total_algo_s += enhance_ms / 1000.0
        total_wall_s += total_ms / 1000.0
        computed_count += 1

        rows.append({
            "group": label,
            "filename": src.name,
            "output_png": dst.name,
            "width": int(u8_out.shape[1]),
            "height": int(u8_out.shape[0]),
            "status": "computed",
            "decode_ms": round(decode_ms, 2),
            "enhance_ms": round(enhance_ms, 2),
            "encode_ms": round(encode_ms, 2),
            "total_ms": round(total_ms, 2),
        })
        print(
            f"[{label}] {idx:2d}/{len(sources)} {src.name} ({u8_out.shape[1]}x{u8_out.shape[0]}) | "
            f"enhance={enhance_ms:.1f} ms | decode={decode_ms:.1f} ms | save={encode_ms:.1f} ms | total={total_ms:.1f} ms",
            flush=True,
        )

    if computed_count:
        print(
            f"[{label} SUMMARY] Computed {computed_count}/{len(sources)} images | "
            f"Pure Adaptive MSR total={total_algo_s:.2f} s (mean {total_algo_s/computed_count:.3f} s/img) | "
            f"End-to-end w/ PNG I/O={total_wall_s:.2f} s (mean {total_wall_s/computed_count:.3f} s/img)",
            flush=True,
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    p.add_argument("--input-dir", type=Path, help="Single input folder of RGB images")
    p.add_argument("--output-dir", type=Path, help="Output folder for --input-dir mode")
    p.add_argument("--project-root", type=Path, default=Path("/content/drive/MyDrive/ECE253_Project"),
                   help="ECE253_Project root for batch --methods mode")
    p.add_argument("--methods", nargs="+", choices=list(TEAMMATE_RELATIVE_DIRS),
                   help="Batch-process ECE253 teammate folders (Ancuti UIEC2Net C3HLM USUIR)")
    p.add_argument("--batch-output-root", type=Path,
                   help="Root directory for --methods outputs (defaults to <project-root>/results/fast_adaptive_msr_postprocess)")
    p.add_argument("--subset", choices=("all", "bottle26"), default="all",
                   help="Process all images in folder or only the 26 bottle-detection test images")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--mode", choices=("pyramid", "fft"), default="pyramid")
    p.add_argument("--min-coarse-sigma", type=float, default=5.0)
    p.add_argument("--threads", type=int, default=0, help="CPU thread count (0 uses os.cpu_count())")
    p.add_argument("--compress-level", type=int, default=1, help="Lossless PNG compression level 0..9 (default 1)")
    p.add_argument("--no-resume", action="store_true", help="Recompute even if output PNG already exists")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    threads = args.threads if args.threads > 0 else (os.cpu_count() or 1)
    torch.set_num_threads(threads)

    baseline_cfg = DEFAULT_BASELINE_CONFIG
    if args.config and args.config.is_file():
        loaded = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and "baselines" in loaded:
            baseline_cfg = loaded["baselines"]

    device = resolve_device(args.device)
    print(f"Device={device} | torch_threads={torch.get_num_threads()} | mode={args.mode} | min_coarse_sigma={args.min_coarse_sigma}", flush=True)

    all_rows: list[dict] = []
    summary_root: Path

    if args.input_dir is not None:
        if args.output_dir is None:
            raise ValueError("--output-dir is required when --input-dir is specified")
        summary_root = args.output_dir
        all_rows.extend(
            process_directory(
                args.input_dir,
                args.output_dir,
                baseline_cfg,
                device=device,
                mode=args.mode,
                min_coarse_sigma=args.min_coarse_sigma,
                subset=args.subset,
                resume=not args.no_resume,
                compress_level=args.compress_level,
                label=args.input_dir.name,
            )
        )
    elif args.methods:
        summary_root = args.batch_output_root or (args.project_root / "results/fast_adaptive_msr_postprocess")
        for method in args.methods:
            in_dir = args.project_root / TEAMMATE_RELATIVE_DIRS[method]
            out_dir = summary_root / f"{method}_then_Adaptive_MSR"
            all_rows.extend(
                process_directory(
                    in_dir,
                    out_dir,
                    baseline_cfg,
                    device=device,
                    mode=args.mode,
                    min_coarse_sigma=args.min_coarse_sigma,
                    subset=args.subset,
                    resume=not args.no_resume,
                    compress_level=args.compress_level,
                    label=f"{method}_then_Adaptive_MSR",
                )
            )
    else:
        raise ValueError("Specify either (--input-dir and --output-dir) or --methods ...")

    if all_rows:
        csv_path = summary_root / "timing_log.csv"
        if not args.no_resume and csv_path.is_file():
            with csv_path.open(newline="", encoding="utf-8") as prev_fh:
                prev_map = {
                    (r["group"], r["filename"]): r
                    for r in csv.DictReader(prev_fh)
                    if r.get("status") == "computed"
                }
            for idx, row in enumerate(all_rows):
                key = (row["group"], row["filename"])
                if row["status"] == "reused" and key in prev_map:
                    prev = prev_map[key]
                    all_rows[idx] = {
                        **row,
                        "decode_ms": float(prev["decode_ms"]),
                        "enhance_ms": float(prev["enhance_ms"]),
                        "encode_ms": float(prev["encode_ms"]),
                        "total_ms": float(prev["total_ms"]),
                    }
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        measured = [r for r in all_rows if float(r["enhance_ms"]) > 0.0]
        manifest = {
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
            "mode": args.mode,
            "min_coarse_sigma": args.min_coarse_sigma,
            "baseline_config": baseline_cfg,
            "subset": args.subset,
            "total_images": len(all_rows),
            "computed_this_run": sum(r["status"] == "computed" for r in all_rows),
            "measured_images": len(measured),
            "mean_enhance_ms": float(np.mean([float(r["enhance_ms"]) for r in measured])) if measured else 0.0,
            "total_enhance_s": float(np.sum([float(r["enhance_ms"]) for r in measured]) / 1000.0) if measured else 0.0,
            "total_wall_s": float(np.sum([float(r["total_ms"]) for r in measured]) / 1000.0) if measured else 0.0,
        }
        (summary_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Saved timing log to {csv_path} and manifest to {summary_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
