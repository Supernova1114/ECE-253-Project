"""Scratch training by default; pretrained initialization and resume are explicit."""

import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dataset import NUIPUIDataset, ensure_splits, split_digest
from losses import ZeroDCELoss
from model import ZeroDCE, initialize_random, verify_parameter_count
from utils import (capture_rng, common_parser, finite_tensor, get_device, load_checkpoint,
                   load_config, record_environment, restore_rng, rgb_metrics,
                   save_checkpoint, seed_everything, tensor_rgb, write_table)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    sums, metrics, count = {}, [], 0
    for batch in loader:
        inputs = batch["input"].to(device)
        _, output, curves = model(inputs)
        loss, parts = criterion(inputs, output, curves)
        for name, value in {"total": loss, **parts}.items():
            finite_tensor(value, f"validation {name}")
            sums[name] = sums.get(name, 0.0) + value.item() * len(inputs)
        for prediction, reference in zip(output, batch["reference"]):
            values = rgb_metrics(tensor_rgb(prediction), tensor_rgb(reference))
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError("Non-finite validation metrics (PSNR can be infinite for an exact match)")
            metrics.append(values)
        count += len(inputs)
    return {f"val_{k}": v/count for k, v in sums.items()} | {
        "val_psnr": float(np.mean([m["psnr"] for m in metrics])),
        "val_ssim": float(np.mean([m["ssim"] for m in metrics]))}


def train(args):
    config = load_config(args)
    config["smoke_test"] = bool(args.smoke_test)
    if args.smoke_test:
        config["epochs"] = args.epochs or 2
        config["batch_size"] = args.batch_size or 2
        config["num_workers"] = 0
        config["image_size"] = max(32, config["loss"]["exposure_patch"])
        if not config["run_name"].endswith("_smoke"):
            config["run_name"] += "_smoke"
    seed_everything(config["seed"], config["deterministic"])
    device = get_device(config["device"])
    if config["mixed_precision"] and device.type != "cuda":
        raise ValueError("Mixed precision is supported only on CUDA; disable it for CPU runs")
    rows = ensure_splits(config["project_root"], config["dataset_root"])
    digest = split_digest(rows)
    root = Path(config["project_root"])
    checkpoints = root / "checkpoints" / config["run_name"]
    logs = root / "logs" / config["run_name"]
    if not args.resume and any(p.exists() and any(p.iterdir()) for p in (checkpoints, logs)):
        raise FileExistsError("Run already exists: choose a new --run-name or use --resume")
    generator = torch.Generator().manual_seed(config["seed"])
    datasets = {split: NUIPUIDataset(rows, split, root, config["dataset_root"], config["image_size"],
                                   (8 if split == "train" else 4) if args.smoke_test else None)
                for split in ("train", "val")}
    loaders = {split: DataLoader(data, batch_size=config["batch_size"], shuffle=split == "train",
                                num_workers=config["num_workers"], pin_memory=device.type == "cuda",
                                generator=generator, persistent_workers=False)
               for split, data in datasets.items()}
    model = ZeroDCE().to(device)
    verify_parameter_count(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["mixed_precision"])
    criterion = ZeroDCELoss(config["loss"]).to(device)
    start, best, history = 0, -float("inf"), []
    provenance = {"mode": "scratch", "pretrained_path": None}
    if args.resume:
        state = load_checkpoint(args.resume)
        if state.get("inference_only"):
            raise ValueError("This historical best is inference-only; resume from last.pth or a periodic checkpoint")
        if state["split_digest"] != digest:
            raise ValueError("Resume manifest differs from saved split")
        # Only storage location, device, run name, workers and epoch budget may change.
        mutable = {"project_root", "dataset_root", "device", "run_name", "num_workers", "epochs"}
        for key in set(config) | set(state["config"]):
            if key not in mutable and config.get(key) != state["config"].get(key):
                raise ValueError(f"Resume configuration mismatch: {key}")
        if config["epochs"] <= state["epoch"]:
            raise ValueError("--epochs is the total budget and must exceed the saved epoch")
        if checkpoints.exists() and (checkpoints / "last.pth").exists():
            last = load_checkpoint(checkpoints / "last.pth")
            if last["epoch"] > state["epoch"]:
                raise ValueError("Refusing to overwrite a newer run; use a new --run-name")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, best, history = state["epoch"], state["best_score"], state["history"]
        provenance = state["initialization"]
        restore_rng(state["rng"], generator)
        best_state = state["best_model"]
        best_epoch = state["best_epoch"]
        print(f"Resuming after epoch {start}; original initialization={provenance['mode']}")
    elif args.pretrained:
        state = load_checkpoint(args.pretrained)
        model.load_state_dict(state["model"] if "model" in state else state, strict=True)
        provenance = {"mode": "pretrained", "pretrained_path": str(Path(args.pretrained).resolve())}
        best_state, best_epoch = None, 0
        print("PRETRAINED initialization: this is not the main scratch experiment")
    else:
        initialize_random(model)
        best_state, best_epoch = None, 0
        print("SCRATCH initialization: no checkpoint or pretrained weights loaded")
    for p in model.parameters():
        finite_tensor(p, "initial parameters")
    logs.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    (logs / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    record_environment(logs)
    print(f"Device={device}; train={len(datasets['train'])}; val={len(datasets['val'])}; best=max validation PSNR")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start+1, config["epochs"]+1):
        began = time.perf_counter()
        model.train()
        totals, count = {}, 0
        for batch in loaders["train"]:
            inputs = batch["input"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config["mixed_precision"]):
                _, enhanced, curves = model(inputs)
            finite_tensor(enhanced, "enhanced image")
            total, parts = criterion(inputs, enhanced, curves)
            for name, value in {"total": total, **parts}.items():
                finite_tensor(value, f"training {name}")
                totals[name] = totals.get(name, 0.0) + value.item() * len(inputs)
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            for parameter in model.parameters():
                finite_tensor(parameter, "updated parameters")
            count += len(inputs)
        validation = validate(model, loaders["val"], criterion, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - began
        memory = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
        record = {"epoch": epoch, **{f"train_{k}": v/count for k, v in totals.items()},
                  **validation, "epoch_seconds": elapsed, "gpu_peak_mib": memory}
        history.append(record)
        improved = validation["val_psnr"] > best
        if improved:
            best, best_epoch = validation["val_psnr"], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        payload = {"format_version": 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scaler": scaler.state_dict(), "epoch": epoch, "config": config,
                   "rng": capture_rng(generator), "split_digest": digest, "best_score": best,
                   "best_epoch": best_epoch, "best_model": best_state, "history": history,
                   "initialization": provenance}
        save_checkpoint(checkpoints / "last.pth", payload)
        if improved:
            save_checkpoint(checkpoints / "best.pth", payload)
        elif not (checkpoints / "best.pth").exists():
            # A resumed run in a new directory retains the historical best for inference.
            save_checkpoint(checkpoints / "best.pth", {"model": best_state, "epoch": best_epoch,
                            "config": config, "initialization": provenance, "split_digest": digest,
                            "inference_only": True})
        if epoch % config["checkpoint_interval"] == 0:
            save_checkpoint(checkpoints / f"epoch_{epoch:04d}.pth", payload)
        write_table(logs / "history.csv", history)
        print(f"Epoch {epoch}/{config['epochs']}: loss={record['train_total']:.5f}, "
              f"val PSNR={record['val_psnr']:.3f}, SSIM={record['val_ssim']:.4f}, {elapsed:.1f}s")
        if epoch == start+1:
            print(f"Peak GPU memory={memory:.1f} MiB; estimated remaining time="
                  f"{elapsed*(config['epochs']-epoch)/3600:.2f} h (excludes checkpoint I/O)")
    print(f"Finished. Best epoch={best_epoch}; validation PSNR={best:.4f}; checkpoints={checkpoints}")


if __name__ == "__main__":
    parser = common_parser(__doc__)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pretrained", help="Explicit pretrained initialization; never used by default")
    mode.add_argument("--resume", help="Resume a trusted resumable checkpoint; --epochs is total epochs")
    train(parser.parse_args())
