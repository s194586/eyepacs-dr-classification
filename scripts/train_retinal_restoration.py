"""Train RGB WDMT or restoration-only baselines using the archived healthy split."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inpainting_experiment import bounded_subset, project_path, write_json
from src.retinal_restoration_corruption import FAMILIES, GENERALIZATION, MATCHED
from src.retinal_restoration_data import (
    CHECKPOINT_VERSION, DEFAULT_IMAGES, DEFAULT_MANIFEST, GENERALIZATION_SEED, IMAGE_SIZE, MATCHED_SEED,
    SMOKE_EYES, SPLIT_SHA256, HealthyTextureDonors, RestorationDataset, compute_device, load_protocol,
    make_loader, new_run,
)
from src.retinal_restoration_evaluation import PRIMARY_SCORE, evaluate_synthetic, selection_mse, summarize_synthetic
from src.retinal_restoration_model import ModelSpec, RetinalRestorationAutoencoder, restoration_loss, wdmt_alpha


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("wdmt", "restoration"), required=True)
    parser.add_argument("--scope", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", action="store_true", help="Use CUDA BF16 autocast")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, help="Defaults to 1e-4 for full or 1e-3 for smoke")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--smoke-steps", type=int, default=16)
    parser.add_argument("--corruption", choices=(*FAMILIES, "mixed"), default="perlin")
    parser.add_argument("--clean-probability", type=float, default=0.20)
    parser.add_argument("--hog", action="store_true")
    parser.add_argument("--skip-strength", type=float, default=0.0)
    parser.add_argument("--region-balanced", action="store_true")
    args = parser.parse_args()
    args.lr = args.lr if args.lr is not None else (1e-3 if args.scope == "smoke" else 1e-4)
    if (min(args.batch_size, args.patience, args.epochs) < 1 or args.workers < 0
            or not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.clean_probability <= 1
            or not 8 <= args.smoke_steps <= 40 or not 0 <= args.seed < 2**32):
        parser.error("Invalid batch, epoch, patience, worker, seed, learning rate, probability or smoke step setting")
    if args.model == "wdmt" and args.region_balanced:
        parser.error("Region-balanced loss is a restoration-only option")
    if args.model == "wdmt" and args.scope == "full" and args.epochs < 21:
        parser.error("WDMT requires at least 21 epochs for selection after skip decay")
    return args


def _train_loss(model, batch, device, args, alpha):
    rgb = batch["observed"].to(device, non_blocking=True)
    target = batch["original"].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
        if model.spec.hog:
            restored, hog = model.forward_with_hog(rgb, alpha=alpha)
        else:
            restored = model(rgb, alpha=alpha)
    if model.spec.baseline == "wdmt":
        loss = F.mse_loss(restored.float(), target)
        if model.spec.hog:
            loss = loss + F.mse_loss(hog.float(), batch["hog"].to(device, non_blocking=True))
        return loss
    return restoration_loss(restored, target, batch["mask"].to(device, non_blocking=True),
                            batch["field"].to(device, non_blocking=True), region_balanced=args.region_balanced)


def _update(model, optimizer, batch, device, args, alpha):
    optimizer.zero_grad(set_to_none=True)
    loss = _train_loss(model, batch, device, args, alpha)
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite restoration loss")
    loss.backward()
    optimizer.step()
    return value


def _save_checkpoint(model, run, directory, epoch, metric):
    path = directory / "best_model.pt"
    temporary = path.with_suffix(".tmp")
    torch.save({"version": CHECKPOINT_VERSION, "run": run, "epoch": epoch, "selection_mse": metric,
                "alpha": 0.0, "model_state": model.state_dict()}, temporary)
    temporary.replace(path)


def _loader(dataset, args, device, *, shuffle=False):
    return make_loader(dataset, batch_size=args.batch_size, workers=args.workers, cuda=device.type == "cuda",
                       shuffle=shuffle, seed=args.seed)


def _validation_loaders(healthy, images, donors, args, device):
    clean = RestorationDataset(healthy, images, role="healthy_validation", seed=MATCHED_SEED)
    matched = RestorationDataset(healthy, images, role="healthy_validation", seed=MATCHED_SEED,
                                 family=args.corruption, donors=donors)
    return _loader(clean, args, device), _loader(matched, args, device)


def _selection(model, clean, matched, device, amp):
    clean_mse = selection_mse(model, clean, device, amp, synthetic=False)
    synthetic_mse = selection_mse(model, matched, device, amp, synthetic=True)
    return {"clean_mse": clean_mse, "synthetic_balanced_mse": synthetic_mse,
            "selection_mse": (clean_mse + synthetic_mse) / 2}


def _smoke(model, optimizer, train_loader, clean, matched, healthy, images, donors, args, device, run, output):
    batch = next(iter(train_loader))
    model.eval()
    with torch.inference_mode():
        initial = _train_loss(model, batch, device, args, 0).item()
    model.train()
    history = []
    for step in range(args.smoke_steps):
        alpha = max(0.0, 1.0 - step / 4) if model.wdmt else 0.0
        value = _update(model, optimizer, batch, device, args, alpha)
        history.append({"step": step + 1, "alpha": alpha, "loss": value})
    model.eval()
    with torch.inference_mode():
        final = _train_loss(model, batch, device, args, 0).item()
    if not math.isfinite(final):
        raise FloatingPointError("Non-finite fixed-minibatch loss after smoke training")
    if not model.wdmt and not batch["mask"].any():
        raise ValueError("Restoration smoke requires an actually modified input")
    selected = _selection(model, clean, matched, device, args.amp)
    _save_checkpoint(model, run, output, None, selected["selection_mse"])
    pd.DataFrame(history).to_csv(output / "smoke_steps.csv", index=False)

    examples = output / "examples"
    results = [evaluate_synthetic(model, loader, device, args.amp, profile, examples / profile, 1)
               for profile, loader in (("clean", clean), ("matched", matched))]
    for family in FAMILIES:
        shifted = RestorationDataset(healthy, images, role="healthy_validation", seed=GENERALIZATION_SEED,
                                     family=family, profile=GENERALIZATION, donors=donors)
        results.append(evaluate_synthetic(model, _loader(shifted, args, device), device, args.amp,
                                          "generalization", examples / "generalization" / family, 1))
    synthetic = pd.concat(results, ignore_index=True)
    synthetic.to_csv(output / "synthetic_scores.csv", index=False)
    write_json(output / "synthetic_metrics.json", summarize_synthetic(synthetic))
    return {"steps": len(history), "fixed_minibatch_eyes": batch["image"],
            "fixed_minibatch_modified_pixels": batch["mask"].sum(dim=(-2, -1)).tolist(),
            "initial_fixed_loss": initial, "final_fixed_loss": final,
            "fixed_loss_reduction_fraction": 1 - final / initial if initial else None,
            **selected}


def _train(model, optimizer, train_loader, clean, matched, args, device, run, output):
    best, best_epoch, stale = math.inf, None, 0
    columns = ("epoch", "alpha", "train_loss", "clean_mse", "synthetic_balanced_mse", "selection_mse")
    with (output / "history.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for epoch in range(args.epochs):
            alpha = wdmt_alpha(epoch) if model.wdmt else 0.0
            train_loader.dataset.set_epoch(epoch)
            model.train()
            total, count = 0.0, 0
            for batch in train_loader:
                size = len(batch["original"])
                total += _update(model, optimizer, batch, device, args, alpha) * size
                count += size
            row = {"epoch": epoch + 1, "alpha": alpha, "train_loss": total / count}
            if not alpha:
                row.update(_selection(model, clean, matched, device, args.amp))
                value = row["selection_mse"]
                if not math.isfinite(value):
                    raise FloatingPointError("Non-finite healthy and synthetic selection loss")
                if value < best:
                    best, best_epoch, stale = value, epoch + 1, 0
                    _save_checkpoint(model, run, output, best_epoch, best)
                else:
                    stale += 1
            writer.writerow(row)
            stream.flush()
            print(f"Epoch {epoch + 1}: alpha={alpha:.2f} train={row['train_loss']:.6f} "
                  f"selection={row.get('selection_mse', 'pending')}", flush=True)
            if stale >= args.patience:
                break
    return {"completed_epochs": epoch + 1, "best_epoch": best_epoch, "selection_mse": best}


def main():
    args = parse_args()
    device = compute_device(args.device, args.amp)
    spec = ModelSpec(args.model, args.base_channels, args.skip_strength, args.hog)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    manifest, images = project_path(args.manifest), project_path(args.images_dir)
    train, validation = load_protocol(manifest)
    healthy = validation.loc[validation.level.eq(0)]
    if args.scope == "smoke":
        train = bounded_subset(train, SMOKE_EYES, args.seed)
        healthy = bounded_subset(healthy, SMOKE_EYES, args.seed)
    donors = HealthyTextureDonors(train, images)
    effective_clean_probability = args.clean_probability if args.scope == "full" and args.model == "restoration" else 0.0
    training = RestorationDataset(train, images, role="train", seed=args.seed, hog=spec.hog,
                                  family="clean" if args.model == "wdmt" else args.corruption,
                                  clean_probability=effective_clean_probability, donors=donors)
    train_loader = _loader(training, args, device, shuffle=True)
    clean, matched = _validation_loaders(healthy, images, donors, args, device)
    output = new_run(args.run_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model = RetinalRestorationAutoencoder(spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-5 if model.wdmt else 0,
                                 amsgrad=model.wdmt)
    run = {**vars(args), "manifest": str(manifest), "images_dir": str(images), "image_size": IMAGE_SIZE,
           "split_sha256": SPLIT_SHA256, "model_spec": asdict(spec), "primary_score": PRIMARY_SCORE,
           "eligible_eyes": {"healthy_train": 18070, "healthy_validation": 3865, "validation": 5268},
           "train_eyes": len(train), "healthy_validation_eyes": len(healthy),
           "effective_clean_probability": effective_clean_probability, "matched_seed": MATCHED_SEED,
           "generalization_seed": GENERALIZATION_SEED, "matched_profile": asdict(MATCHED),
           "generalization_profile": asdict(GENERALIZATION), "parameters": sum(p.numel() for p in model.parameters()),
           "torch": str(torch.__version__), "cuda": torch.version.cuda,
           "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
    write_json(output / "run.json", run)
    if args.scope == "smoke":
        summary = _smoke(model, optimizer, train_loader, clean, matched, healthy, images, donors, args, device, run, output)
    else:
        summary = _train(model, optimizer, train_loader, clean, matched, args, device, run, output)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        summary.update(peak_cuda_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                       peak_cuda_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30)
    write_json(output / "summary.json", {**summary, "seconds": perf_counter() - started})
    print(f"{spec.baseline} {args.scope} complete. Results in {output}", flush=True)


if __name__ == "__main__":
    main()
