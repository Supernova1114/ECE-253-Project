"""Batch CLI runner for C3HLM Python port, mirroring c3hlm_main.m and supporting CPU & Colab GPU."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import json
import time
import warnings
from pathlib import Path

try:
    from .core import C3HLMConfig, c3hlm_restore
    from .resize_utils import NonRGBImageError, load_rgb_image, save_png
except ImportError:
    from core import C3HLMConfig, c3hlm_restore
    from resize_utils import NonRGBImageError, load_rgb_image, save_png

SUPPORTED_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _maybe_empty_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _process_one(task: tuple[str, str, str, C3HLMConfig, bool]) -> dict | None:
    in_path_s, out_path_s, rel_name, cfg, apply_exif = task
    in_path = Path(in_path_s)
    out_path = Path(out_path_s)

    try:
        img_u8 = load_rgb_image(in_path, apply_exif=apply_exif)
    except NonRGBImageError as exc:
        warnings.warn(f"Skipping {rel_name}: {exc}", RuntimeWarning)
        return None

    res = c3hlm_restore(img_u8, cfg)
    save_png(out_path, res.image)

    row = {
        "rel_name": rel_name,
        "output_path": str(out_path),
        "mode": res.mode,
        "orig_h": res.orig_hw[0],
        "orig_w": res.orig_hw[1],
        "proc_h": res.proc_hw[0],
        "proc_w": res.proc_hw[1],
        "airlight_r": float(res.airlight[0]),
        "airlight_g": float(res.airlight[1]),
        "airlight_b": float(res.airlight[2]),
        "wls_solver": res.wls.solver,
        "wls_iterations": res.wls.iterations,
        "wls_relative_residual": res.wls.relative_residual,
        "wls_converged": res.wls.converged,
        "wls_num_unknowns": res.wls.num_unknowns,
        "wls_nnz": res.wls.nnz,
        "vmhwm_mb": res.memory_mb.get("process_vmhwm_mb"),
        "rss_after_mb": res.memory_mb.get("rss_after_mb"),
        "cuda_peak_allocated_mb": res.memory_mb.get("cuda_peak_allocated_mb"),
        "cuda_peak_reserved_mb": res.memory_mb.get("cuda_peak_reserved_mb"),
        **res.timings_s,
        **res.stats,
    }
    del img_u8, res
    gc.collect()
    if cfg.mode == "gpu_fast":
        _maybe_empty_cuda_cache()
    return row


def find_images(input_dir: Path) -> list[Path]:
    return [
        p for p in sorted(input_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch underwater image restoration using Python C3HLM (Wang et al., TGRS 2024)."
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Folder of input images (searched recursively).")
    parser.add_argument("--output-dir", required=True, type=Path, help="Folder where restored PNGs are saved.")
    parser.add_argument(
        "--mode",
        choices=["faithful", "fast", "gpu_fast"],
        default="faithful",
        help="Execution mode: faithful (CPU PyAMG), fast (CPU Min-FGS), gpu_fast (PyTorch CUDA).",
    )
    parser.add_argument("--device", default="auto", help="Device for gpu_fast mode: auto, cuda, cuda:N, or cpu (test only).")
    parser.add_argument("--max-size", type=int, default=2048, help="Longest side limit before processing (0 = disable, default: 2048).")
    parser.add_argument("--keep-size", dest="keep_size", action="store_true", default=True, help="Resize result back to original resolution (default: True).")
    parser.add_argument("--no-keep-size", dest="keep_size", action="store_false", help="Keep internal processed resolution.")
    parser.add_argument("--pixel-num", type=int, default=None, help="Override target SLIC superpixels (default: 50000 faithful, 20000 gpu_fast).")
    parser.add_argument("--kmeans-k", type=int, default=None, help="Override haze-line K-Means clusters (default: 2000 faithful, 1000 gpu_fast).")
    parser.add_argument("--slic-iters", type=int, default=None, help="Override SLIC iterations (default: 10 faithful/fast, 6 gpu_fast).")
    parser.add_argument("--kmeans-iters", type=int, default=None, help="Override K-Means max iterations (default: 100 faithful/fast, 30 gpu_fast).")
    parser.add_argument("--fgs-iters", type=int, default=3, help="Number of Min-FGS WLS sweeps in fast/gpu_fast modes (default: 3).")
    parser.add_argument("--airlight-spacing", type=float, default=None, help="Override airlight candidate grid spacing (default: 0.02).")
    parser.add_argument(
        "--wls-solver",
        choices=["auto", "pyamg", "spsolve", "adi_pcg", "fgs"],
        default=None,
        help="Override WLS solver in CPU faithful/fast modes.",
    )
    parser.add_argument(
        "--amg-method",
        choices=["smoothed_aggregation", "ruge_stuben", "pairwise"],
        default="smoothed_aggregation",
        help="PyAMG hierarchy builder in faithful mode (default: smoothed_aggregation).",
    )
    parser.add_argument("--wls-tol", type=float, default=1e-4, help="Iterative WLS CG tolerance in faithful mode (default: 1e-4).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for K-Means++ (-1 for non-deterministic).")
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU worker processes (forced to 1 in gpu_fast mode).")
    parser.add_argument("--apply-exif", action="store_true", default=False, help="Apply EXIF orientation (MATLAB imread ignores EXIF).")
    parser.add_argument("--save-report", action="store_true", default=False, help="Write run_metrics.csv and run_summary.json into output-dir.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    files = find_images(input_dir)
    if not files:
        raise FileNotFoundError(f"No supported images found under {input_dir}")

    cfg = C3HLMConfig(
        mode=args.mode,
        device=args.device,
        max_size=args.max_size,
        keep_size=args.keep_size,
        pixel_num=args.pixel_num,
        kmeans_k=args.kmeans_k,
        slic_max_iter=args.slic_iters,
        kmeans_max_iter=args.kmeans_iters,
        fgs_iters=args.fgs_iters,
        airlight_spacing=args.airlight_spacing,
        wls_solver=args.wls_solver,
        amg_method=args.amg_method,
        wls_tol=args.wls_tol,
        seed=None if args.seed < 0 else args.seed,
        return_uint8=(args.mode == "gpu_fast"),
    )

    workers = args.workers
    if cfg.mode == "gpu_fast" and workers > 1:
        warnings.warn(
            "Forcing --workers=1 in gpu_fast mode to prevent multi-process CUDA context OOM.",
            RuntimeWarning,
        )
        workers = 1

    tasks: list[tuple[str, str, str, C3HLMConfig, bool]] = []
    for in_path in files:
        rel_path = in_path.relative_to(input_dir)
        out_stem = in_path.stem.replace("_input", "")
        out_path = output_dir / rel_path.parent / f"{out_stem}.png"
        tasks.append((str(in_path), str(out_path), str(rel_path), cfg, args.apply_exif))

    print(
        f"Processing {len(tasks)} images from {input_dir} -> {output_dir} "
        f"(mode={cfg.mode}, device={cfg.device}, max_size={cfg.max_size}, keep_size={cfg.keep_size})"
    )
    t_all = time.perf_counter()
    rows: list[dict] = []

    if workers <= 1:
        for idx, task in enumerate(tasks, 1):
            row = _process_one(task)
            if row is None:
                continue
            rows.append(row)
            vram_str = (
                f" VRAM={row['cuda_peak_allocated_mb']:.1f}MB"
                if row.get("cuda_peak_allocated_mb") is not None
                else ""
            )
            print(
                f"[{idx}/{len(tasks)}] {row['rel_name']}  "
                f"({row['orig_w']}x{row['orig_h']} -> {row['proc_w']}x{row['proc_h']})  "
                f"total={row['total_s']:.2f}s  wls={row['wls_solver']}[it={row['wls_iterations']}, res={row['wls_relative_residual']:.2e}]  "
                f"VmHWM={row['vmhwm_mb']:.1f}MB{vram_str}"
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, row in enumerate(ex.map(_process_one, tasks), 1):
                if row is None:
                    continue
                rows.append(row)
                print(
                    f"[{idx}/{len(tasks)}] {row['rel_name']}  total={row['total_s']:.2f}s  "
                    f"wls={row['wls_solver']}[it={row['wls_iterations']}, res={row['wls_relative_residual']:.2e}]"
                )

    elapsed = time.perf_counter() - t_all
    print(f"Done {len(rows)}/{len(tasks)} images in {elapsed:.2f} s")

    if args.save_report and rows:
        csv_path = output_dir / "run_metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        cuda_allocs = [r["cuda_peak_allocated_mb"] for r in rows if r.get("cuda_peak_allocated_mb") is not None]
        cuda_resv = [r["cuda_peak_reserved_mb"] for r in rows if r.get("cuda_peak_reserved_mb") is not None]
        summary = {
            "count": len(rows),
            "total_wall_s": elapsed,
            "mode": cfg.mode,
            "device": rows[0].get("device"),
            "max_size": cfg.max_size,
            "keep_size": cfg.keep_size,
            "mean_image_total_s": sum(r["total_s"] for r in rows) / len(rows),
            "mean_wls_iterations": sum(r["wls_iterations"] for r in rows) / len(rows),
            "max_wls_relative_residual": max(r["wls_relative_residual"] for r in rows),
            "max_vmhwm_mb": max((r["vmhwm_mb"] or 0.0) for r in rows),
            "max_cuda_peak_allocated_mb": max(cuda_allocs) if cuda_allocs else None,
            "max_cuda_peak_reserved_mb": max(cuda_resv) if cuda_resv else None,
        }
        (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved report to {csv_path} and {output_dir / 'run_summary.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
