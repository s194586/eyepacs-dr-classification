"""Evaluate a frozen pretrained retinal patch bank on the canonical EyePACS validation split."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_anomaly import sample_masked_local_embeddings
from src.frozen_v2_evaluation import (
    METADATA, describe, elapsed_seconds, metadata_row, paired_summary, read_reference_scores,
    save_map_panels, score_summary, start_timer,
)
from src.inpainting_experiment import bounded_subset, load_splits, project_path, sha256_file, split_digest, write_json
from src.pretrained_patch_anomaly import (
    IMAGE_SIZE, IMAGENET_SHA256, IMAGENET_WEIGHTS, PATCHCORE_LAYER_DIMENSION, POOL_SIZE, SCORE_NAMES,
    SHARED_SCORE_NAMES, STRIDES, RetinalPatchDataset, eligible_patch_cells, fit_bank,
    load_pretrained_encoder, local_embeddings, pixel_heatmap, score_patches, verify_manifest,
)
from src.scoring_visualization import save_pr_curves, save_roc_curves, save_severity_distributions


V2_RUN = Path("results/autoencoder_v2/full_512_seed42_01")
V2_FOLLOWUP = Path("results/autoencoder_v2/frozen_followup")
WEIGHTS = Path("results/pretrained_weights/wide_resnet50_2-95faca4d.pth")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("smoke", "pilot", "full"), default="pilot")
    parser.add_argument("--protocol", choices=("matched", "patchcore"), default="matched")
    parser.add_argument("--bank-selection", choices=("random", "coreset"), default="random")
    parser.add_argument("--bank-size", type=int, default=4096)
    parser.add_argument("--patches-per-reference", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--query-chunk", type=int, default=512)
    parser.add_argument("--memory-chunk", type=int, default=4096)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--split-config", type=Path, default=V2_RUN/"config.json")
    parser.add_argument("--v2-pilot-report", type=Path, default=V2_FOLLOWUP/"features_20261125T003046_035127Z")
    parser.add_argument("--v2-full-report", type=Path, default=V2_FOLLOWUP/"features_20261125T004032_544544Z")
    parser.add_argument("--v1-report", type=Path, default=Path("results/autoencoder_features/ae256_long_seed42"))
    args = parser.parse_args(argv)
    if min(args.bank_size, args.patches_per_reference, args.batch_size, args.query_chunk, args.memory_chunk) < 1:
        parser.error("Batch, bank, sample and chunk sizes must be positive")
    if args.workers < 0 or args.bootstrap_draws < 0:
        parser.error("Worker and bootstrap counts must be nonnegative")
    if args.protocol == "matched" and args.bank_selection != "random":
        parser.error("The matched V2 protocol uses the original random bank selection")
    return args


def read_csv(path):
    return pd.read_csv(path, dtype={"image": str, "patient_id": str})


def prepare_frames(args):
    config = json.loads(project_path(args.split_config).read_text(encoding="utf-8"))
    if config["image_size"] != IMAGE_SIZE or config["labels_sha256"] != sha256_file(config["labels_csv"]):
        raise ValueError("Expected unchanged labels and 512-pixel V2 preprocessing")
    labels = load_splits(config)
    if split_digest(labels) != config["split_sha256"]:
        raise ValueError("The canonical patient split does not match the archived configuration")
    paths = project_path(args.v2_pilot_report)
    reference = verify_manifest(read_csv(paths/"reference_full_rgb_used.csv"), labels, "train")
    pilot = verify_manifest(read_csv(paths/"validation_used.csv"), labels, "val")
    if (len(reference), len(pilot)) != (250, 128):
        raise ValueError("The matched V2 manifests must contain 250 healthy and 128 validation images")
    full = labels.loc[labels.split.eq("val"), METADATA].reset_index(drop=True)
    if args.scope == "smoke":
        reference = bounded_subset(reference, 8, config["seed"])
        used = bounded_subset(pilot, 8, config["seed"])
    else:
        used = full if args.scope == "full" else pilot
    if set(reference.patient_id) & set(used.patient_id):
        raise ValueError("Patient overlap between the healthy reference and validation")
    return config, reference, used, full


def historical_scores(args, full, used, reference):
    pilot_dir, full_dir = map(project_path, (args.v2_pilot_report, args.v2_full_report))
    v1_path, v2_path = project_path(args.v1_report)/"per_image_scores.csv", full_dir/"scores.csv"
    v2_names = tuple(f"full_rgb_{name}" for name in SHARED_SCORE_NAMES)
    v1 = read_reference_scores(v1_path, full, used, SHARED_SCORE_NAMES).add_prefix("v1_")
    v2 = read_reference_scores(v2_path, full, used, (*v2_names, "full_rgb_eligible_cells"))
    grid = v2.pop("full_rgb_eligible_cells").to_numpy(dtype=int)
    reference_path = pilot_dir/"reference_full_rgb_used.csv"
    ref_counts = read_csv(reference_path).set_index("image").loc[reference.image, "eligible_cells"].to_numpy()
    paths = (v1_path, v2_path, reference_path, pilot_dir/"validation_used.csv")
    return pd.concat([v1, v2.rename(columns=dict(zip(v2_names, ("v2_"+name for name in SHARED_SCORE_NAMES))))],
                     axis=1), ref_counts, grid, {str(path): sha256_file(path) for path in paths}


def make_loader(frame, split, config, args, device):
    return DataLoader(
        RetinalPatchDataset(frame, config["images_dir"], split, config["mask_threshold"]),
        batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(config["seed"]),
    )


def extract_batch(model, batch, device, args):
    rgb = batch["image"].to(device, non_blocking=True)
    fov = batch["valid_mask"].to(device, non_blocking=True)
    with torch.amp.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
        fine, coarse = model(rgb)
    features = local_embeddings(fine, coarse, args.protocol)
    cells = eligible_patch_cells(fov)
    if features.shape[-2:] != cells.shape[-2:] or not cells.flatten(1).any(1).all():
        raise ValueError(f"Incompatible or empty retinal feature grid for {batch['image_name']}")
    return features, cells, fov, {"layer2": list(fine.shape[1:]), "layer3": list(coarse.shape[1:]),
                                 "embedding": list(features.shape[1:])}


@torch.inference_mode()
def fit_healthy_bank(model, reference, counts, config, args, device, output):
    rng = np.random.default_rng(config["seed"])
    candidates, observed = [], []
    start = start_timer(device)
    for batch in tqdm(make_loader(reference, "train", config, args, device), desc="Healthy patch bank", unit="batch"):
        features, cells, _, shapes = extract_batch(model, batch, device, args)
        observed.extend(cells.sum(dim=(1, 2)).cpu().tolist())
        candidates.append(sample_masked_local_embeddings(
            features, cells, patches_per_image=args.patches_per_reference, random_generator=rng,
        ))
    if not np.array_equal(counts, observed):
        raise ValueError("Healthy reference eligibility differs from the archived V2 scoring geometry")
    extraction_seconds = elapsed_seconds(start, device)
    start = start_timer(device)
    reference_bank = fit_bank(np.concatenate(candidates), args.bank_size, config["seed"], args.bank_selection, device)
    fit_seconds = elapsed_seconds(start, device)
    reference.assign(eligible_cells=observed).to_csv(output/"reference_used.csv", index=False)
    np.savez_compressed(output/"bank.npz", vectors=reference_bank.memory_bank,
                        channel_mean=reference_bank.standardizer.mean, channel_scale=reference_bank.standardizer.scale)
    return reference_bank, {
        "feature_shapes_chw": shapes, "candidate_count": reference_bank.candidate_count,
        "bank_size": len(reference_bank.memory_bank), "bank_bytes_float32": reference_bank.memory_bank.nbytes,
        "reference_image_count": len(reference), "reference_patient_count": reference.patient_id.nunique(),
        "reference_extraction_with_loader_seconds": extraction_seconds, "bank_fit_seconds": fit_seconds,
        "max_distance_block_float32_bytes": 4*args.query_chunk*min(args.memory_chunk, len(reference_bank.memory_bank)),
    }


@torch.inference_mode()
def evaluate(model, bank, used, expected_cells, config, args, device, output):
    memory = torch.from_numpy(bank.memory_bank).to(device)
    start = start_timer(device)
    rows, shown, compute_seconds = [], set(), 0.0
    for batch in tqdm(make_loader(used, "val", config, args, device), desc="Validation patch scores", unit="batch"):
        compute_start = start_timer(device)
        features, cells, fov, _ = extract_batch(model, batch, device, args)
        scores, distance_map = score_patches(features, cells, bank, memory, args.query_chunk, args.memory_chunk)
        compute_seconds += elapsed_seconds(compute_start, device)
        values = {name: score.cpu().numpy() for name, score in scores.items()}
        counts = cells.sum(dim=(1, 2)).cpu().numpy()
        for i in range(len(cells)):
            row = metadata_row(batch, i)
            rows.append({**row, "eligible_cells": counts[i], **{name: values[name][i] for name in SCORE_NAMES}})
            if row["level"] not in shown:
                shown.add(row["level"])
                image = batch["image"][i].permute(1, 2, 0).numpy()
                heat = pixel_heatmap(distance_map[i], fov[i, 0]).cpu().numpy()
                filename = output/"examples"/f"level_{row['level']}_{row['image']}"
                save_map_panels(filename.with_suffix(".png"), image, [("Patch kNN distance", heat, 1.2)])
                np.savez_compressed(filename.with_suffix(".npz"), pixel_heatmap=heat,
                                    feature_grid_distances=distance_map[i].cpu().numpy())
    frame = pd.DataFrame(rows)
    if not frame.image.equals(used.image) or not np.array_equal(frame.eligible_cells.to_numpy(), expected_cells):
        raise ValueError("Validation IDs or patch eligibility diverged from the archived V2 scoring geometry")
    return frame, {
        "validation_wall_seconds": elapsed_seconds(start, device),
        "validation_compute_seconds": compute_seconds,
        "validation_compute_ms_per_image": 1000*compute_seconds/len(frame),
        "eligible_cells": describe(frame.eligible_cells),
        "distances_evaluated": int(frame.eligible_cells.sum())*len(bank.memory_bank),
    }


def report_endpoint(frame, seed, draws, output):
    names = [*SCORE_NAMES, *(f"{version}_{name}" for version in ("v1", "v2") for name in SHARED_SCORE_NAMES)]
    scores = {name: score_summary(frame, name, draws, seed) for name in names}
    y = frame.binary_label.to_numpy()
    prevalence = float(y.mean())
    output.mkdir()
    if len(np.unique(y)) == 2:
        for plot, key, name in ((save_roc_curves, "roc_auc", "roc.png"),
                                (save_pr_curves, "average_precision", "pr.png")):
            values = {score: scores[score][key]["value"] for score in names}
            args = (prevalence,) if key == "average_precision" else ()
            plot(y, frame, names, values, *args, output/name)
    save_severity_distributions(frame.level.to_numpy(), frame, names, output)
    return {
        "n_images": len(frame), "n_patients": frame.patient_id.nunique(), "prevalence": prevalence,
        "level_counts": frame.level.value_counts().sort_index().to_dict(), "scores": scores,
        "paired_comparisons": [
            paired_summary(frame, f"{version}_{method}", method, draws, seed)
            for version in ("v1", "v2") for method in SHARED_SCORE_NAMES
        ],
    }


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    config, reference, used, full = prepare_frames(args)
    historical, reference_cells, evaluation_cells, archive = historical_scores(args, full, used, reference)
    torch.manual_seed(config["seed"])
    model = load_pretrained_encoder(project_path(args.weights), device)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = ROOT/"results"/"pretrained_patch_anomaly"/f"{args.scope}_{args.protocol}_{args.bank_selection}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Writing {output}", flush=True)
    used.to_csv(output/"validation_used.csv", index=False)
    write_json(output/"run_config.json", {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "split_config": config, "archive_sha256": archive, "seed": config["seed"],
        "weights_enum": IMAGENET_WEIGHTS.name, "weights_url": IMAGENET_WEIGHTS.url,
        "weights_sha256": IMAGENET_SHA256, "image_size": IMAGE_SIZE, "preprocessing": "crop_resize",
        "imagenet_rgb_mean": IMAGENET_WEIGHTS.transforms().mean, "imagenet_rgb_std": IMAGENET_WEIGHTS.transforms().std,
        "strides": STRIDES, "neighborhood_size": POOL_SIZE,
        "patchcore_dimension_per_layer": PATCHCORE_LAYER_DIMENSION, "projection_dim_for_coreset": 128,
        "primary_score_for_comparison": "local_knn_max", "fit_split": "healthy train",
        "knn": "1-nearest Euclidean after train-only channel standardization and L2 normalization",
        "amp_effective": args.amp and device.type == "cuda", "torch": torch.__version__,
        "torchvision": torchvision.__version__, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "test_evaluated": False,
    })
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    bank, fit_stats = fit_healthy_bank(model, reference, reference_cells, config, args, device, output)
    frame, inference_stats = evaluate(model, bank, used, evaluation_cells, config, args, device, output)
    frame = pd.concat([frame, historical], axis=1)
    frame.to_csv(output/"scores.csv", index=False)
    primary = report_endpoint(frame, config["seed"], args.bootstrap_draws, output/"dr_1_to_4")
    exploratory = report_endpoint(frame.loc[frame.level.ne(1)], config["seed"], args.bootstrap_draws,
                                  output/"dr_2_to_4")
    write_json(output/"metrics.json", {
        "scope": args.scope, "protocol": args.protocol, "bank_selection": args.bank_selection,
        "primary": primary, "exploratory_excluding_level_1": exploratory,
        **fit_stats, **inference_stats, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    })
    print(f"Saved {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
