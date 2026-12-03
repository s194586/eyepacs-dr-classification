"""Run the fixed 2,000-train / 256-validation DR0 RGB capacity experiment."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_retinal_restoration import _train_loss
from src.inpainting_experiment import PROJECT_ROOT, sha256_file, write_json
from src.retinal_restoration_comparison_data import (
    BATCH_SIZE, CLEAN_PROBABILITY, EPOCHS, SEED, TRAIN_EYES, VALIDATION_EYES, VALIDATION_SELECTION_SEED,
    batch_arrays, cache_digest, cohorts, edit_digest, gpu_batch, load_cache, make_training_schedule,
    make_validation_schedule, schedule_table, validation_table,
)
from src.retinal_restoration_comparison_eval import build_panel, evaluate, load_rois, save_reference_examples
from src.retinal_restoration_corruption import MATCHED
from src.retinal_restoration_data import (
    GENERALIZATION_SEED, IMAGE_SIZE, MATCHED_SEED, OUTPUT_ROOT, SPLIT_SHA256, compute_device, new_run,
)
from src.retinal_restoration_diagnostics import tensor_digest
from src.retinal_restoration_model import ModelSpec, RetinalRestorationAutoencoder


CONFIGS = {"A": (16, 0.0), "B": (32, 0.0), "C": (64, 0.0), "D": (64, 0.25)}
MILESTONES = (0, 1, 3, 5, 10)
LR = 1e-4
GIB = 2**30
ROI_PATH = PROJECT_ROOT / "configs/retinal_restoration_healthy_rois.json"
TRAIN_ARGS = SimpleNamespace(amp=True, region_balanced=False)


@contextmanager
def _lease(root):
    """OS file locking releases the exclusive experiment lease after an interruption."""
    with (root / ".lease").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"1")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def _new_directory(destination, root):
    """Publish complete artifacts together and keep interrupted writes for inspection."""
    staging = destination.with_name(f".pending_{destination.name}_{uuid4().hex[:8]}")
    if destination.exists() or not all(path.resolve().is_relative_to(root.resolve()) for path in (destination, staging)):
        raise ValueError(f"Expected a new directory inside the experiment: {destination}")
    staging.mkdir(parents=True)
    yield staging
    staging.rename(destination)


def _model(label, device):
    width, skip = CONFIGS[label]
    torch.manual_seed(SEED)
    model = RetinalRestorationAutoencoder(ModelSpec("restoration", width, skip_strength=skip)).to(device)
    return model, torch.optim.Adam(model.parameters(), lr=LR)


def _update(model, optimizer, batch, device):
    optimizer.zero_grad(set_to_none=True)
    loss = _train_loss(model, batch, device, TRAIN_ARGS, 0.0)
    loss.backward()
    optimizer.step()
    return loss.detach()


def _preflight(train, plan, root, device):
    free, total = torch.cuda.mem_get_info(device)
    budget = min(9.5 * GIB, free - GIB)
    if budget <= 0:
        raise RuntimeError("No CUDA memory available for the requested batch size")
    torch.cuda.set_per_process_memory_fraction(budget / total, device=device.index)
    print(f"CUDA free {free/GIB:.2f} GiB of {total/GIB:.2f} GiB. Two-update memory check per configuration.", flush=True)
    report = {"free_gib": free / GIB, "total_gib": total / GIB, "allocator_cap_gib": budget / GIB, "models": {}}
    for label in CONFIGS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model, optimizer = _model(label, device)
        batch = gpu_batch(batch_arrays(train, plan.edits, plan.order[:BATCH_SIZE]), device)
        for _ in range(2):
            loss = _update(model, optimizer, batch, device)
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"Non-finite CUDA preflight loss in {label}")
        allocated = torch.cuda.max_memory_allocated(device) / GIB
        reserved = torch.cuda.max_memory_reserved(device) / GIB
        report["models"][label] = {"updates": 2, "allocated_gib": allocated, "reserved_gib": reserved}
        print(f"{label} memory check passed, {reserved:.2f} GiB reserved.", flush=True)
        del model, optimizer, batch, loss
    if not (root / "cuda_preflight.json").exists():
        write_json(root / "cuda_preflight.json", report)
    torch.cuda.empty_cache()


def _checkpoint(target, label, epoch, model, optimizer, signature, stats, initial):
    path = target / f"epoch_{epoch:02d}.pt"
    if path.exists():
        raise FileExistsError(path)
    temporary = target / f".pending_{uuid4().hex}.pt"
    torch.save({"label": label, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "protocol_sha256": signature, "stats": stats, "initial_weights_sha256": initial}, temporary)
    temporary.rename(path)
    write_json(path.with_suffix(".json"), stats)


def _evaluate_epoch(model, validation, pairs, boxes, device, target, root, label, epoch):
    directory = target / "evaluations" / f"epoch_{epoch:02d}"
    if directory.exists():
        return
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with _new_directory(directory, root) as staging:
        evaluate(model, validation, pairs, boxes, device, staging)
        torch.cuda.synchronize(device)
        write_json(staging / "runtime.json", {"seconds": perf_counter() - started,
                   "allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
                   "reserved_gib": torch.cuda.max_memory_reserved(device) / GIB})
    print(f"{label} epoch {epoch:02d} validation complete, six profiles × {VALIDATION_EYES} DR0 eyes.", flush=True)


def _train_epoch(model, optimizer, train, plan, device, label, epoch):
    model.train()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    total = torch.zeros((), device=device)
    started = perf_counter()
    steps = 0
    for offset in range(0, len(plan.order), BATCH_SIZE):
        batch = gpu_batch(batch_arrays(train, plan.edits, plan.order[offset:offset + BATCH_SIZE]), device)
        total += _update(model, optimizer, batch, device)
        steps += 1
        if steps % 125 == 0:
            value = total.item() / steps
            if not math.isfinite(value):
                raise FloatingPointError(f"Non-finite loss in {label}, epoch {epoch}, step {steps}")
            print(f"{label} epoch {epoch:02d}/{EPOCHS} step {steps:03d}/{TRAIN_EYES//BATCH_SIZE} loss {value:.5f}", flush=True)
    torch.cuda.synchronize(device)
    cumulative_steps = {int(state["step"].item()) for state in optimizer.state.values()}
    if steps != TRAIN_EYES // BATCH_SIZE or cumulative_steps != {steps * epoch}:
        raise RuntimeError("Unexpected optimizer step count")
    optimizer.zero_grad(set_to_none=True)
    return {"epoch": epoch, "updates": steps, "cumulative_updates": steps * epoch, "loss": total.item() / steps,
            "schedule_sha256": plan.digest, "seconds": perf_counter() - started,
            "allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
            "reserved_gib": torch.cuda.max_memory_reserved(device) / GIB}


def _run_model(label, root, train, validation, plans, pairs, boxes, signature, device):
    target = root / label
    checkpoints = target / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    model, optimizer = _model(label, device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    initial = tensor_digest(model.state_dict().values())
    description = {"model": label, "base_channels": CONFIGS[label][0], "skip_strength": CONFIGS[label][1],
                   "parameters": params, "initial_weights_sha256": initial}
    if not (target / "model.json").exists():
        write_json(target / "model.json", description)
    previous = sorted(checkpoints.glob("epoch_*.pt"))
    if previous:
        state = torch.load(previous[-1], map_location="cpu", weights_only=True)
        start = state["epoch"]
        expect = [f"epoch_{epoch:02d}.pt" for epoch in range(start + 1)]
        if (state["label"], state["protocol_sha256"], state["initial_weights_sha256"]) != (label, signature, initial) or [p.name for p in previous] != expect:
            raise ValueError("Saved checkpoints disagree with the frozen comparison protocol")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if not previous[-1].with_suffix(".json").exists():
            write_json(previous[-1].with_suffix(".json"), state["stats"])
        del state
    else:
        start = 0
        _checkpoint(checkpoints, label, 0, model, optimizer, signature, {"epoch": 0, "updates": 0}, initial)
    if start in MILESTONES:
        _evaluate_epoch(model, validation, pairs, boxes, device, target, root, label, start)
    for epoch in range(start + 1, EPOCHS + 1):
        train_metrics = _train_epoch(model, optimizer, train, plans[epoch - 1], device, label, epoch)
        _checkpoint(checkpoints, label, epoch, model, optimizer, signature, train_metrics, initial)
        if epoch in MILESTONES:
            _evaluate_epoch(model, validation, pairs, boxes, device, target, root, label, epoch)
    print(f"{label} complete, all {EPOCHS} bounded training epochs and all five snapshots.", flush=True)
    return description


def _paired_metrics(eyes):
    endpoint = eyes.loc[eyes.epoch.eq(EPOCHS)]
    columns = ("rgb_mae", "rgb_ssim", "anomaly_restored_mae", "unaffected_restored_mae",
               "strong_edge_ratio", "strong_edge_cosine", "pixel_roc_auc", "pixel_ap")
    rows = []
    for first, second in (("A", "B"), ("A", "C"), ("B", "C"), ("C", "D")):
        for profile, group in endpoint.groupby("profile"):
            a = group[group.model.eq(first)].set_index(["image", "patient_id"])
            b = group[group.model.eq(second)].set_index(["image", "patient_id"])
            if not a.index.equals(b.index) or len(a) != VALIDATION_EYES:
                raise ValueError("Paired validation roster differs across models")
            for column in columns:
                diff = (b[column] - a[column]).dropna().to_numpy()
                if len(diff):
                    draws = np.random.default_rng(SEED).integers(len(diff), size=(2000, len(diff)))
                    lo, hi = np.quantile(diff[draws].mean(axis=1), (0.025, 0.975))
                    rows.append({"reference": first, "variant": second, "profile": profile, "metric": column,
                                 "patients": len(diff), "variant_minus_reference": diff.mean(), "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def _render_panels(root, output, boxes):
    for profile_folder in sorted((root / "reference_examples").iterdir()):
        profile = profile_folder.name
        for reference in sorted(profile_folder.iterdir()):
            image = reference.name
            for epoch in MILESTONES:
                examples = [(f"{label}  |  width {width}  |  coarse skip {skip:g}",
                             root / label / "evaluations" / f"epoch_{epoch:02d}" / "examples" / profile / image)
                            for label, (width, skip) in CONFIGS.items()]
                build_panel(output / profile / image / f"epoch_{epoch:02d}.png", reference, examples,
                            boxes[image], f"{image}   |   {profile.replace('_', ' ')}   |   epoch {epoch:02d}")


def _deliver(root, models, boxes):
    eye_tables, anatomy_tables, timings = [], [], []
    for model in models:
        label = model["model"]
        for epoch in range(EPOCHS + 1):
            path = root / label
            row = {**model, **json.loads((path / "checkpoints" / f"epoch_{epoch:02d}.json").read_text())}
            if epoch in MILESTONES:
                evaluation = path / "evaluations" / f"epoch_{epoch:02d}"
                identifiers = {"model": label, "epoch": epoch}
                eye_tables.append(pd.read_csv(evaluation / "eye_metrics.csv", dtype={"patient_id": str}).assign(**identifiers))
                anatomy_tables.append(pd.read_csv(evaluation / "anatomy_metrics.csv").assign(**identifiers))
                row.update({f"evaluation_{k}": v for k, v in json.loads((evaluation / "runtime.json").read_text()).items()})
            timings.append(row)
    eyes = pd.concat(eye_tables, ignore_index=True)
    anatomy = pd.concat(anatomy_tables, ignore_index=True)
    expected = len(CONFIGS) * len(MILESTONES) * VALIDATION_EYES * 6
    if len(eyes) != expected or eyes.duplicated(["model", "epoch", "profile", "image"]).any():
        raise ValueError("Incomplete or duplicate eye-level validation results")
    eyes["anomaly_mae_change"] = eyes.anomaly_restored_mae - eyes.anomaly_input_mae
    eyes["anomaly_improved"] = np.where(eyes.anomaly_input_mae.notna(), eyes.anomaly_mae_change.lt(0).astype(float), np.nan)
    grouped = eyes.groupby(["model", "epoch", "profile"])
    means = grouped.mean(numeric_only=True).join(grouped.agg(eyes=("image", "size"),
                          localization_eyes=("pixel_ap", "count"), improved_eyes=("anomaly_improved", "sum")))
    roi_group = anatomy.groupby(["model", "epoch", "profile", "roi"])
    roi_means = roi_group[["pixels", "mae", "ssim", "strong_edge_ratio", "strong_edge_cosine"]].mean()

    with _new_directory(root / "comparison", root) as output:
        eyes.to_csv(output / "per_eye.csv", index=False)
        means.to_csv(output / "metrics_by_profile.csv")
        anatomy.to_csv(output / "per_eye_anatomy.csv", index=False)
        roi_means.to_csv(output / "anatomy_by_profile.csv")
        pd.DataFrame(timings).to_csv(output / "epoch_timings.csv", index=False)
        pd.DataFrame(models).to_csv(output / "parameters.csv", index=False)
        _paired_metrics(eyes).to_csv(output / "paired_epoch10.csv", index=False)
        _render_panels(root, output / "panels", boxes)


def _run(root, args, device):
    started = perf_counter()
    train_frame, validation_frame = cohorts()
    print(f"Using {len(train_frame)} DR0 training eyes and {len(validation_frame)} disjoint DR0 validation patients.", flush=True)
    train = load_cache(train_frame, args.data_threads)
    validation = load_cache(validation_frame, args.data_threads)
    boxes = load_rois(args.roi_config, validation.images)
    print("Original 512 RGB images cached. Freezing the shared Perlin and validation schedules.", flush=True)
    plans = make_training_schedule(train, args.data_threads)
    pairs = make_validation_schedule(validation, train, args.data_threads)
    protocol = {"kind": "bounded_retinal_restoration_capacity", "configs": {k: list(v) for k, v in CONFIGS.items()},
                "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "milestones": list(MILESTONES),
                "train_eyes": TRAIN_EYES, "validation_eyes": VALIDATION_EYES, "train_patients": train.frame.patient_id.nunique(),
                "optimizer": "Adam", "lr": LR, "seed": SEED, "clean_probability": CLEAN_PROBABILITY,
                "loss": "default FOV MSE + SSIM", "precision": "BF16 autocast / FP32 loss", "split_sha256": SPLIT_SHA256,
                "train_cache_sha256": cache_digest(train), "validation_cache_sha256": cache_digest(validation),
                "validation_selection_seed": VALIDATION_SELECTION_SEED, "perlin_validation_seed": MATCHED_SEED,
                "held_out_family_seed": GENERALIZATION_SEED, "corruption_profile": {k: list(v) for k, v in vars(MATCHED).items()},
                "epochs_sha256": [plan.digest for plan in plans], "rois_sha256": sha256_file(args.roi_config),
                "validation_sha256": {k: edit_digest(v, np.arange(len(validation.images))) for k, v in pairs.items()},
                "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device)}
    path = root / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Existing run has a different protocol or data fingerprint")
    else:
        with _new_directory(root / "manifests", root) as output:
            train.frame.to_csv(output / "train_eyes.csv", index=False)
            validation.frame.to_csv(output / "validation_eyes.csv", index=False)
            schedule_table(train, plans).to_csv(output / "training_schedule.csv", index=False)
            validation_table(validation, pairs).to_csv(output / "validation_pairs.csv", index=False)
        write_json(path, protocol)
    if not (root / "reference_examples").exists():
        with _new_directory(root / "reference_examples", root) as output:
            save_reference_examples(output, validation, pairs, boxes)
    write_json(root / f"setup_{uuid4().hex[:8]}.json", {"seconds": perf_counter() - started, "data_threads": args.data_threads})
    _preflight(train, plans[0], root, device)
    models = []
    for label in CONFIGS:
        models.append(_run_model(label, root, train, validation, plans, pairs, boxes, sha256_file(path), device))
        gc.collect()
        torch.cuda.empty_cache()
    if models[2]["initial_weights_sha256"] != models[3]["initial_weights_sha256"]:
        raise ValueError("C and D must have identical initial parameters")
    if not (root / "comparison").exists():
        _deliver(root, models, boxes)
    if not (root / "complete.json").exists():
        write_json(root / "complete.json", {"configurations": list(CONFIGS), "epochs_per_configuration": EPOCHS,
                   "updates_per_configuration": EPOCHS * TRAIN_EYES // BATCH_SIZE, "last_invocation_seconds": perf_counter() - started})
    print(f"All four training and validation runs complete. Results in {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-threads", type=int, default=8)
    parser.add_argument("--roi-config", type=Path, default=ROI_PATH, help="Private healthy-validation ROI file")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name) or args.data_threads < 1:
        parser.error("Use a valid run name and at least one data thread")
    if not args.roi_config.is_file():
        parser.error("Supply the archived private ROI file using --roi-config")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    compute_device("cuda", amp=True)
    device = torch.device("cuda", torch.cuda.current_device())
    root = (OUTPUT_ROOT / args.run_name).resolve() if args.resume else new_run(args.run_name)
    if args.resume and (not root.is_relative_to(OUTPUT_ROOT.resolve()) or not (root / "protocol.json").is_file()):
        parser.error("Resume expects an existing bounded comparison with a frozen protocol")
    with _lease(root):
        _run(root, args, device)


if __name__ == "__main__":
    main()
