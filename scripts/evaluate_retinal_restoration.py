"""Evaluate a saved restoration model on synthetic or real EyePACS validation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inpainting_experiment import bounded_subset, project_path, sha256_file, write_json
from src.retinal_restoration_corruption import FAMILIES, CorruptionProfile
from src.retinal_restoration_data import (
    CHECKPOINT_VERSION, IMAGE_SIZE, OUTPUT_ROOT, SMOKE_EYES, SPLIT_SHA256, HealthyTextureDonors,
    RestorationDataset, compute_device, load_protocol, make_loader, new_run,
)
from src.retinal_restoration_evaluation import (
    HISTORICAL_VALIDATION, PRIMARY_SCORE, attach_history, evaluate_real, evaluate_synthetic,
    real_endpoints, summarize_synthetic,
)
from src.retinal_restoration_model import ModelSpec, RetinalRestorationAutoencoder


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("synthetic", "real"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", action="store_true", help="Use CUDA BF16 autocast")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--examples-per-group", type=int, default=2)
    parser.add_argument("--save-all", action="store_true", help="Save native maps and RGB for all evaluated eyes")
    parser.add_argument("--compare-history", action="store_true", help="Pair archived V1, V2 and PatchCore validation scores")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or min(args.workers, args.examples_per_group, args.bootstrap_draws, args.bootstrap_seed) < 0:
        parser.error("Batch size must be positive and worker, example and bootstrap settings nonnegative")
    if args.scope != "real" and args.compare_history:
        parser.error("Historical comparisons require real validation")
    return args


def _checkpoint(path, scope):
    path = project_path(path)
    if not path.is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("Use a checkpoint from results/retinal_restoration")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    run = saved["run"]
    if (saved["version"] != CHECKPOINT_VERSION or saved["alpha"] != 0 or run["image_size"] != IMAGE_SIZE
            or run["split_sha256"] != SPLIT_SHA256 or run["primary_score"] != PRIMARY_SCORE):
        raise ValueError("Checkpoint does not match the RGB restoration evaluation protocol")
    if scope == "real" and (run["scope"] != "full" or saved["epoch"] is None):
        raise ValueError("Real validation requires a selected full-training checkpoint")
    return path, saved


def _loader(dataset, args, device):
    return make_loader(dataset, batch_size=args.batch_size, workers=args.workers, cuda=device.type == "cuda")


def _synthetic(model, train, validation, run, args, device, output, examples_per_group):
    healthy = validation.loc[validation.level.eq(0)]
    if run["scope"] == "smoke":
        train = bounded_subset(train, SMOKE_EYES, run["seed"])
        healthy = bounded_subset(healthy, SMOKE_EYES, run["seed"])
    images = Path(run["images_dir"])
    donors = HealthyTextureDonors(train, images)
    matched = CorruptionProfile(**run["matched_profile"])
    shifted = CorruptionProfile(**run["generalization_profile"])
    subsets = [
        ("clean", "clean", run["matched_seed"], matched),
        ("matched", run["corruption"], run["matched_seed"], matched),
    ]
    shifted_families = FAMILIES if run["scope"] == "smoke" else ("mixed",)
    subsets.extend(("generalization", family, run["generalization_seed"], shifted) for family in shifted_families)
    frames = []
    for profile, family, seed, config in subsets:
        dataset = RestorationDataset(healthy, images, role="healthy_validation", seed=seed, family=family,
                                     profile=config, donors=donors)
        folder = output / "examples" / profile
        if profile == "generalization" and run["scope"] == "smoke":
            folder /= family
        frames.append(evaluate_synthetic(model, _loader(dataset, args, device), device, args.amp,
                                         profile, folder, examples_per_group))
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(output / "synthetic_scores.csv", index=False)
    return summarize_synthetic(frame)


def _real(model, validation, run, args, device, output, examples_per_group):
    dataset = RestorationDataset(validation, Path(run["images_dir"]), role="real_validation", seed=0)
    frame, scores = evaluate_real(model, _loader(dataset, args, device), device, args.amp,
                                  output / "examples", examples_per_group)
    if frame.image.tolist() != validation.image.tolist() or not np.isfinite(frame[PRIMARY_SCORE]).all():
        raise ValueError("Primary scores must cover the complete original validation split in order")
    if args.compare_history:
        attach_history(frame, validation)
    frame.to_csv(output / "validation_scores.csv", index=False)
    return real_endpoints(frame, scores, args.bootstrap_draws, args.bootstrap_seed,
                          history=HISTORICAL_VALIDATION if args.compare_history else ())


def main():
    args = parse_args()
    device = compute_device(args.device, args.amp)
    path, saved = _checkpoint(args.checkpoint, args.scope)
    run = saved["run"]
    train, validation = load_protocol(run["manifest"])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = RetinalRestorationAutoencoder(ModelSpec(**run["model_spec"]))
    model.load_state_dict(saved["model_state"])
    model.to(device).eval()
    output = new_run(args.run_name)
    examples_per_group = None if args.save_all else args.examples_per_group
    write_json(output / "evaluation.json", {
        **vars(args), "checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
        "checkpoint_epoch": saved["epoch"], "training_scope": run["scope"], "split_sha256": SPLIT_SHA256,
        "primary_score": PRIMARY_SCORE, "history": HISTORICAL_VALIDATION if args.compare_history else {},
    })
    if args.scope == "synthetic":
        metrics = _synthetic(model, train, validation, run, args, device, output, examples_per_group)
    else:
        metrics = _real(model, validation, run, args, device, output, examples_per_group)
    write_json(output / "metrics.json", metrics)
    print(f"{args.scope} validation complete. Results in {output}", flush=True)


if __name__ == "__main__":
    main()
