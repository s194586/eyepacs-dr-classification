"""Run two 500-step fixed-batch comparisons or a bounded CUDA capacity benchmark."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_retinal_restoration import _update
from src.inpainting_experiment import bounded_subset, write_json
from src.retinal_restoration_data import (
    DEFAULT_IMAGES, DEFAULT_MANIFEST, MATCHED_SEED, SPLIT_SHA256, RestorationDataset, compute_device,
    load_protocol, make_loader, new_run,
)
from src.retinal_restoration_diagnostics import (
    audit_coupling, audit_ssim, fidelity_rows, save_progression, tensor_digest, verify_pair_batch,
)
from src.retinal_restoration_model import ModelSpec, RetinalRestorationAutoencoder


STEPS = (0, 50, 100, 250, 500)
WIDTHS = (16, 32, 64)
BATCHES = (1, 2, 4, 6, 8, 12, 16, 24, 32)
MODEL_SEED = 42
VALIDATION_SELECTION_SEED = 42500
TRAIN_RESEED = 42501
OVERFIT_LR = 1e-3
OBJECTIVES = {"default": "MSE + SSIM", "region_weighted": "Region-weighted MSE + SSIM"}
GIB = 2**30


def _batches(frame, role, seed, *, hog=False):
    dataset = RestorationDataset(frame, DEFAULT_IMAGES, role=role, seed=seed, family="perlin", hog=hog)
    return list(make_loader(dataset, batch_size=2, workers=0, cuda=False))


def _to_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def _pair_digest(batch):
    return tensor_digest(batch[key] for key in ("observed", "original", "mask", "field"))


def _parameter_counts():
    rows = []
    for width in WIDTHS:
        specs = (ModelSpec("wdmt", width), ModelSpec("wdmt", width, hog=True),
                 ModelSpec("restoration", width), ModelSpec("restoration", width, skip_strength=0.25))
        for spec in specs:
            model = RetinalRestorationAutoencoder(spec)
            rows.append({"architecture": spec.baseline, "width": width, "hog": spec.hog,
                         "skip_strength": spec.skip_strength,
                         "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    return rows


def _u8(rgb):
    return np.rint(rgb.float().cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)


def _panel_examples(cohorts):
    choices = {}
    for cohort in ("fixed_train", "validation_perlin"):
        batch = cohorts[cohort][0]
        for index, image in enumerate(batch["image"]):
            choices[(cohort, image)] = {"cohort": cohort, "image": image,
                                        "original": _u8(batch["original"][index]),
                                        "observed": _u8(batch["observed"][index]),
                                        "mask": batch["mask"][index].cpu().numpy(), "snapshots": {}}
    return choices


@torch.inference_mode()
def _snapshot(model, cohorts, choices, device, objective, step):
    model.eval()
    rows = []
    for cohort, batches in cohorts.items():
        if cohort in ("validation_clean", "reseeded_train") and step not in (0, STEPS[-1]):
            continue
        for cpu_batch in batches:
            batch = _to_device(cpu_batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(batch["observed"])
            rows.extend({"objective": objective, "cohort": cohort, "step": step, **row}
                        for row in fidelity_rows(prediction, batch))
            for index, eye in enumerate(batch["image"]):
                entry = choices.get((cohort, eye))
                if entry is not None:
                    entry["snapshots"].setdefault(objective, {})[step] = _u8(prediction[index])
    return rows


def _save_panels(output, choices):
    for (cohort, eye), example in choices.items():
        path = output / "panels" / cohort / eye
        path.mkdir(parents=True)
        Image.fromarray(example["original"]).save(path / "clean_rgb.png")
        Image.fromarray(example["observed"]).save(path / "corrupted_rgb.png")
        Image.fromarray(example["mask"].astype(np.uint8) * 255).save(path / "exact_mask.png")
        for objective, snapshots in example["snapshots"].items():
            target = path / objective
            target.mkdir()
            for step, rgb in snapshots.items():
                Image.fromarray(rgb).save(target / f"step_{step:03d}_rgb.png")
        labeled = {OBJECTIVES[name]: example["snapshots"][name] for name in OBJECTIVES}
        save_progression(path / "progression.png", example, labeled, detail=False)
        save_progression(path / "detail.png", example, labeled, detail=True)


def _overfit(fixed, train, validation, output, device, width):
    healthy = validation.loc[validation.level.eq(0)]
    shuffled = healthy.sample(frac=1, random_state=VALIDATION_SELECTION_SEED)
    val = shuffled.drop_duplicates("patient_id").head(24).sort_values("image")
    assert len(val) == val.patient_id.nunique() == 24
    assert train.patient_id.nunique() == len(train) == 2
    assert set(train.patient_id).isdisjoint(val.patient_id)
    holdout = _batches(val, "healthy_validation", MATCHED_SEED)
    reseeded = _batches(train, "train", TRAIN_RESEED)
    clean = [{**batch, "observed": batch["original"], "mask": torch.zeros_like(batch["mask"])} for batch in holdout]
    assert not torch.equal(reseeded[0]["mask"], fixed["mask"])
    cohorts = {"fixed_train": [fixed], "validation_perlin": holdout, "reseeded_train": reseeded,
               "validation_clean": clean}
    manifest = []
    for name, batches in cohorts.items():
        for batch in batches:
            metadata = verify_pair_batch(batch, "val" if name.startswith("validation") else "train",
                                         modified=name != "validation_clean")
            manifest.extend({"cohort": name, **row} for row in metadata)
    pd.DataFrame(manifest).to_csv(output / "pairs.csv", index=False)

    torch.manual_seed(MODEL_SEED)
    spec = ModelSpec("restoration", width)
    initial = RetinalRestorationAutoencoder(spec).state_dict()
    initial_sha = tensor_digest(initial.values())
    fixed_sha = _pair_digest(fixed)
    fixed = _to_device(fixed, device)
    choices = _panel_examples(cohorts)
    write_json(output / "overfit_protocol.json", {
        "steps_per_objective": STEPS[-1], "reported_steps": STEPS, "width": width, "lr": OVERFIT_LR,
        "batch": len(fixed["image"]), "initial_weights_sha256": initial_sha, "fixed_pair_sha256": fixed_sha,
        "fixed_train_images": fixed["image"], "validation_selection_seed": VALIDATION_SELECTION_SEED,
        "validation_corruption_seed": MATCHED_SEED, "reseeded_train_corruption_seed": TRAIN_RESEED,
        "validation_eyes_and_patients": len(val), "precision": "CUDA BF16 model and FP32 reconstruction loss",
    })

    metrics, completed = [], {}
    with (output / "optimizer_steps.csv").open("x", encoding="utf-8", newline="") as stream:
        loss_trace = csv.writer(stream)
        loss_trace.writerow(("objective", "step", "pre_update_loss"))
        for objective in OBJECTIVES:
            model = RetinalRestorationAutoencoder(spec)
            model.load_state_dict(initial)
            assert tensor_digest(model.state_dict().values()) == initial_sha
            model.to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=OVERFIT_LR)
            args = SimpleNamespace(amp=True, region_balanced=objective == "region_weighted")
            if objective == "default":
                write_json(output / "numerical_audit.json", {"ssim": audit_ssim(device), "coupling": audit_coupling(model, fixed)})
            started = perf_counter()
            metrics.extend(_snapshot(model, cohorts, choices, device, objective, 0))
            model.train()
            for step in range(1, STEPS[-1] + 1):
                loss = _update(model, optimizer, fixed, device, args, alpha=0.0)
                loss_trace.writerow((objective, step, loss))
                if step in STEPS:
                    metrics.extend(_snapshot(model, cohorts, choices, device, objective, step))
                    model.train()
                    pd.DataFrame(metrics).to_csv(output / "per_eye_metrics.csv", index=False)
                if step % 25 == 0:
                    stream.flush()
                    print(f"{objective} {step}/{STEPS[-1]}  loss {loss:.6f}", flush=True)
            torch.cuda.synchronize(device)
            recorded_steps = {int(state["step"].item()) for state in optimizer.state.values()}
            assert len(optimizer.state) == len(list(model.parameters())) and recorded_steps == {STEPS[-1]}
            assert _pair_digest(fixed) == fixed_sha
            completed[objective] = {"optimizer_steps_per_parameter": recorded_steps.pop(),
                                    "seconds_including_diagnostic_snapshots": perf_counter() - started,
                                    "final_weights_sha256": tensor_digest(model.state_dict().values())}
            del optimizer, model
    frame = pd.DataFrame(metrics)
    frame["anomaly_mae_improved"] = frame.anomaly_restored_mae.lt(frame.anomaly_input_mae)
    key = ["objective", "step", "cohort"]
    grouped = frame.groupby(key)
    averages = grouped.mean(numeric_only=True).drop(columns="anomaly_mae_improved")
    counts = grouped.agg(eyes=("image", "size"), anomalous_eyes=("anomaly_input_mae", "count"),
                         eyes_with_lower_anomaly_mae=("anomaly_mae_improved", "sum"))
    counts.join(averages).reset_index().to_csv(output / "metrics_by_step.csv", index=False)
    _save_panels(output, choices)
    write_json(output / "completed.json", completed)


def _cuda_case(spec, batch_size, cpu_batch, device, balanced):
    model = RetinalRestorationAutoencoder(spec).to(device).train()
    repeats = (batch_size + len(cpu_batch["image"]) - 1) // len(cpu_batch["image"])
    needed = ("original", "hog") if spec.baseline == "wdmt" else ("original", "observed", "mask", "field")
    batch = {key: cpu_batch[key].repeat((repeats,) + (1,) * (cpu_batch[key].ndim - 1))[:batch_size].to(device)
             for key in needed}
    if spec.baseline == "wdmt":
        batch["observed"] = batch["original"]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-5 if model.wdmt else 0,
                                 amsgrad=model.wdmt)
    args = SimpleNamespace(amp=True, region_balanced=balanced)
    durations = []
    for step in range(5):
        torch.cuda.synchronize(device)
        start = perf_counter()
        _update(model, optimizer, batch, device, args, alpha=0.95 if model.wdmt else 0.0)
        torch.cuda.synchronize(device)
        if step >= 2:
            durations.append(perf_counter() - start)
    seconds = median(durations)
    return {"status": "measured", "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
            "median_step_ms": seconds * 1000, "eyes_per_second": batch_size / seconds}


def _cuda_grid(cpu_batch, output, device, objective):
    free, total = torch.cuda.mem_get_info(device)
    budget = min(9.5 * GIB, free - GIB)
    if budget <= 0:
        raise RuntimeError("Insufficient free CUDA memory for the short capacity checks")
    torch.cuda.set_per_process_memory_fraction(budget / total, device=torch.cuda.current_device())
    write_json(output / "cuda_protocol.json", {"allocator_budget_gib": budget / GIB, "free_gib_at_start": free / GIB,
               "total_gib": total / GIB, "warmup_steps": 2, "measured_steps": 3, "wdmt_alpha": 0.95,
               "batch_sizes": BATCHES, "widths": WIDTHS, "restoration_objective": objective,
               "data": "Repeated DR0 fixed pairs resident on the GPU", "precision": "CUDA BF16 autocast"})
    rows = []
    for baseline in ("restoration", "wdmt"):
        for width in WIDTHS:
            spec = ModelSpec(baseline, width, hog=baseline == "wdmt")
            name = objective if baseline == "restoration" else "rgb_hog_mse"
            for size in BATCHES:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                row = {"architecture": baseline, "objective": name, "width": width, "batch_size": size}
                try:
                    row.update(_cuda_case(spec, size, cpu_batch, device, name == "region_weighted"))
                except torch.cuda.OutOfMemoryError:
                    row.update(status="allocator_limit", peak_allocated_gib=torch.cuda.max_memory_allocated(device) / GIB,
                               peak_reserved_gib=torch.cuda.max_memory_reserved(device) / GIB)
                rows.append(row)
                pd.DataFrame(rows).to_csv(output / "cuda_grid.csv", index=False)
                print(f"{baseline} width {width} batch {size}  {row['status']}  "
                      f"{row['peak_reserved_gib']:.2f} GiB reserved", flush=True)
                if row["status"] == "allocator_limit":
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("overfit", "cuda-grid"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--base-channels", type=int, choices=WIDTHS, default=16, help="Width for fixed-batch overfit")
    parser.add_argument("--grid-objective", choices=tuple(OBJECTIVES), default="default")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    cv2.setNumThreads(1)
    device = compute_device("cuda", amp=True)
    train, validation = load_protocol(DEFAULT_MANIFEST)
    train = bounded_subset(train, 2, MODEL_SEED)
    fixed, = _batches(train, "train", MODEL_SEED, hog=args.mode == "cuda-grid")
    verify_pair_batch(fixed, "train", modified=True)
    output = new_run(args.run_name)
    write_json(output / "environment.json", {"device": torch.cuda.get_device_name(device),
               "torch": str(torch.__version__), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
               "split_sha256": SPLIT_SHA256, "image_size": 512, "mode": args.mode})
    pd.DataFrame(_parameter_counts()).to_csv(output / "parameters.csv", index=False)
    if args.mode == "overfit":
        _overfit(fixed, train, validation, output, device, args.base_channels)
    else:
        _cuda_grid(fixed, output, device, args.grid_objective)
    print(f"Diagnostic complete. Results in {output}", flush=True)


if __name__ == "__main__":
    main()
