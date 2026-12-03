"""Validation-only ConvNeXt-Large PatchCore with archived EyePACS controls."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.convnext_patch_anomaly import (
    CHANNELS, CHECKPOINT_SHA256, GEOMETRY, MODES, PATCH_COUNTS, REPRESENTATIONS, RESOLUTIONS, WEIGHTS,
    Budget, ConvNeXtRetinalDataset, eligible_cells, fit_nested_bank, load_encoder, make_embeddings,
    nested_positions, nested_reference_order,
)
from src.dino_patch_anomaly import extract_positions, render_patch_heatmap
from src.frozen_v2_evaluation import (
    METADATA, elapsed_seconds, metadata_row, paired_summary, read_reference_scores, save_map_panels,
    score_summary, start_timer,
)
from src.inpainting_experiment import bounded_subset, sha256_file, split_digest, validate_splits, write_json
from src.pretrained_patch_anomaly import SCORE_NAMES, score_patches, verify_manifest

SEED = 42
RAW = ROOT / "data/eyepacs_raw/train"
V2 = ROOT / "results/autoencoder_v2/full_512_seed42_01"
WRN = ROOT / "results/pretrained_patch_anomaly"
ORIGINAL = WRN / "full_patchcore_random_20261125T020112_684100Z"
PILOT = WRN / "pilot_patchcore_random_20261125T011032_865230Z"
QUALITY = ROOT / ("results/quality_audit_20261128_4c28c9/followup_20261128_182218_154/quality_filtered/scores.csv")
DINO = ROOT / "results/dino_patch_anomaly_20261128_7aa2"
DENSE = (Budget(250, 32, 4096), Budget(250, 128, 4096), Budget(250, 128, 16384), Budget(1000, 32, 16384))
INITIAL = ("stage1:direct", "stage2:direct", "stage1_stage2:direct", "stage2_stage3:direct",
           "stage1_stage2:neighborhood")
CONFIGS = tuple(f"{name}:{mode}" for name in REPRESENTATIONS for mode in MODES)
TOP5 = "local_knn_top5pct_mean"
QUERY_CHUNK = 1024
MEMORY_CHUNK = 4096


def read_frame(path):
    return pd.read_csv(path, dtype={"image": str, "patient_id": str})


def load_inputs(scope, count):
    config_path = V2 / "config.json"
    split_path = V2 / "split_manifest.csv"
    labels_path = RAW.parent / "trainLabels.csv"
    anchor_path = ORIGINAL / "reference_used.csv"
    pilot_path = PILOT / "validation_used.csv"
    full_path = ORIGINAL / "validation_used.csv"
    configuration = json.loads(config_path.read_text(encoding="utf-8"))
    canonical = validate_splits(read_frame(split_path))
    if (split_digest(canonical) != configuration["split_sha256"] or sha256_file(labels_path) != configuration["labels_sha256"]
            or configuration["seed"] != SEED or configuration["mask_threshold"] != .02):
        raise ValueError("Original split or preprocessing metadata differs from the archived config")
    full = canonical.loc[canonical.split.eq("val"), METADATA].reset_index(drop=True)
    pilot = verify_manifest(read_frame(pilot_path), canonical, "val")
    anchor = read_frame(anchor_path)
    if (len(full) != 5268 or len(anchor) != 250 or len(pilot) != 128 or
            tuple(pilot.level.value_counts().sort_index()) != (94, 9, 19, 3, 3) or
            not full.equals(verify_manifest(read_frame(full_path), canonical, "val"))):
        raise ValueError("Historical reference and validation cohorts differ from their archives")
    if scope == "extension":
        validation = bounded_subset(full.loc[~full.patient_id.isin(pilot.patient_id)], 512, SEED)
    elif scope == "smoke":
        validation = bounded_subset(pilot, 8, SEED)
    else:
        validation = full if scope == "full" else pilot
    reference = nested_reference_order(canonical, anchor, validation, count, SEED)
    paths = (config_path, split_path, labels_path, anchor_path, pilot_path, full_path)
    return reference, validation, full, pilot, {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def historical_scores(full, pilot, validation):
    sources = {"wrn": (ORIGINAL / "scores.csv", full, SCORE_NAMES),
               "wrn_quality": (QUALITY, full, SCORE_NAMES)}
    if validation.image.isin(pilot.image).all():
        for resolution in RESOLUTIONS:
            columns = tuple(f"intermediate_{name}" for name in SCORE_NAMES)
            sources[f"dino_{resolution}_block6"] = (
                DINO / f"pilot_{resolution}_dinov2_registers/scores.csv", pilot, columns,
            )
        sources["dino_512_block12"] = (DINO / "pilot_512_dinov2_registers/scores.csv", pilot,
                                        tuple(f"final_{name}" for name in SCORE_NAMES))
    adapted, hashes = {}, {}
    for name, (path, source_cohort, columns) in sources.items():
        scores = read_reference_scores(path, source_cohort, validation, columns)
        adapted.update({f"{name}__{method}": scores[col] for col, method in zip(columns, SCORE_NAMES)})
        hashes[str(path.relative_to(ROOT))] = sha256_file(path)
    return pd.DataFrame(adapted), tuple(sources), hashes


def make_loader(frame, size, workers):
    return DataLoader(ConvNeXtRetinalDataset(frame, RAW, size, .02), batch_size=1, shuffle=False,
                      num_workers=workers, pin_memory=True, generator=torch.Generator().manual_seed(SEED))


def parse_config(config):
    name, mode = config.split(":")
    return REPRESENTATIONS[name], mode


def name_arm(config, budget):
    return f"{config.replace(':', '_')}__{budget.name}"


def extract(model, batch, specs, device):
    rgb = batch["image"].to(device, non_blocking=True)
    fov = batch["valid_mask"].to(device, non_blocking=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        features = model(rgb)
    maps = make_embeddings(features, specs)
    by_stride = {GEOMETRY[stages[0]].stride for stages, _ in specs}
    cells = {stride: eligible_cells(fov, stride) for stride in by_stride}
    if not all(mask.any() for mask in cells.values()) or not all(torch.isfinite(x).all() for x in maps.values()):
        raise FloatingPointError(f"Empty FOV or nonfinite embeddings on {batch['image_name'][0]}")
    return maps, cells, fov


def collect_reference(model, reference, resolutions, configs, budgets, workers, device, output):
    specs = tuple(parse_config(config) for config in configs)
    cache = {spec: [] for spec in specs}
    slot_rows = []
    start = start_timer(device)
    for slot, batch in enumerate(tqdm(make_loader(reference, resolutions, workers), desc="Reference embeddings", unit="eye")):
        maps, masks, _ = extract(model, batch, specs, device)
        count = max(budget.patches for budget in budgets if slot < budget.references)
        eye = batch["image_name"][0]
        positions = {stride: nested_positions(mask[0], eye, SEED, count) for stride, mask in masks.items()}
        for stride, ids in positions.items():
            slot_rows.append({"image": eye, "reference_slot": slot, "stride": stride,
                              "eligible_cells": int(masks[stride].sum()), "sampled": count,
                              "indices": " ".join(map(str, ids.cpu().tolist()))})
        for spec in specs:
            stride = GEOMETRY[spec[0][0]].stride
            cache[spec].append(extract_positions(maps[spec][0], positions[stride]))
    seconds = elapsed_seconds(start, device)
    positions = pd.DataFrame(slot_rows)
    positions.to_csv(output / "reference_patch_samples.csv", index=False)
    return cache, positions, seconds


def fit_banks(reference, cache, positions, configs, budgets, device, output):
    banks, coverage, memberships = {}, {}, {}
    start = start_timer(device)
    for config in configs:
        spec = parse_config(config)
        stride = GEOMETRY[spec[0][0]].stride
        counts = positions.loc[positions.stride.eq(stride), "eligible_cells"].to_numpy()
        for budget in budgets:
            arm = name_arm(config, budget)
            bank, ids = fit_nested_bank(cache[spec], budget, SEED)
            banks[arm] = (spec, bank)
            image_ids = reference.iloc[ids[:, 0]].reset_index(drop=True)
            manifest = image_ids.assign(reference_slot=ids[:, 0], patch_rank=ids[:, 1])
            manifest.to_csv(output / f"bank_members_{arm}.csv", index=False)
            np.savez_compressed(output / f"bank_{arm}.npz", vectors=bank.memory_bank,
                                channel_mean=bank.standardizer.mean, channel_scale=bank.standardizer.scale)
            eligible = counts[:budget.references]
            coverage[arm] = {
                **asdict(budget), "bank_width": bank.memory_bank.shape[1], "candidates": bank.candidate_count,
                "reference_patients": reference.iloc[:budget.references].patient_id.nunique(),
                "eyes_in_bank": manifest.image.nunique(), "patients_in_bank": manifest.patient_id.nunique(),
                "reference_eligible_min_median_max": [eligible.min(), np.median(eligible), eligible.max()],
                "median_sampled_fraction_per_eye": float(np.median(budget.patches / eligible)),
            }
            memberships[arm] = set(map(tuple, ids.tolist()))
    for name in coverage:
        coverage[name]["same_candidate_slot_rank_count"] = {
            other: len(memberships[name] & members) for other, members in memberships.items() if other != name
        }
    return banks, coverage, elapsed_seconds(start, device)


def evaluate(model, validation, banks, args, device, output):
    specs = tuple(dict.fromkeys(spec for spec, _ in banks.values()))
    memories = {name: torch.from_numpy(bank.memory_bank).to(device) for name, (_, bank) in banks.items()}
    rows, shown = [], set()
    wall = start_timer(device)
    extraction = scoring = 0.
    for batch in tqdm(make_loader(validation, args.resolution, args.workers), desc="Validation", unit="eye"):
        started = start_timer(device)
        maps, masks, fov = extract(model, batch, specs, device)
        extraction += elapsed_seconds(started, device)
        started = start_timer(device)
        row = metadata_row(batch, 0)
        row.update({f"eligible_stride_{stride}": int(mask.sum()) for stride, mask in masks.items()})
        distance_maps = {}
        for arm, (spec, bank) in banks.items():
            stride = GEOMETRY[spec[0][0]].stride
            scores, distances = score_patches(maps[spec], masks[stride], bank, memories[arm], QUERY_CHUNK, MEMORY_CHUNK)
            row.update({f"{arm}__{method}": float(values.item()) for method, values in scores.items()})
            if row["level"] not in shown:
                distance_maps[arm] = (distances[0], stride)
        scoring += elapsed_seconds(started, device)
        rows.append(row)
        if distance_maps:
            shown.add(row["level"])
            original = batch["image"][0].permute(1, 2, 0).numpy()
            filename = output / "examples" / f"grade_{row['level']}_{row['image']}"
            panels, arrays = [], {}
            for arm, (distances, stride) in distance_maps.items():
                heatmap = render_patch_heatmap(distances, fov[0, 0], stride).cpu().numpy()
                panels.append((arm.replace("__", " "), heatmap, 1.4))
                arrays[f"{arm}_pixels"] = heatmap
                arrays[f"{arm}_cells"] = distances.cpu().numpy()
            save_map_panels(filename.with_suffix(".png"), original, panels)
            np.savez_compressed(filename.with_suffix(".npz"), fov=fov[0, 0].cpu().numpy(), **arrays)

    frame = pd.DataFrame(rows)
    if not frame[METADATA].equals(validation[METADATA]) or not np.isfinite(frame.drop(columns=METADATA)).all().all():
        raise ValueError("Validation order, metadata or scores are invalid")
    return frame, {
        "validation_wall_with_io_and_maps_seconds": elapsed_seconds(wall, device),
        "extraction_seconds": extraction, "knn_seconds": scoring,
        "compute_ms_per_eye": 1000 * (extraction + scoring) / len(frame),
        "images": len(frame), "patients": validation.patient_id.nunique(),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "distance_block_max_bytes": 4 * QUERY_CHUNK * min(MEMORY_CHUNK, max(b.memory_bank.shape[0] for _, b in banks.values())),
        "eligible_min_median_max": {key: [frame[key].min(), frame[key].median(), frame[key].max()]
                                    for key in frame if key.startswith("eligible_stride_")},
    }


def report_scores(frame, arms, baselines, draws, output):
    all_methods = (*baselines, *arms)
    metrics, pairs = [], []
    for endpoint, cohort in (("dr_1_to_4", frame), ("dr_2_to_4", frame.loc[frame.level.ne(1)])):
        print(f"Patient bootstrap {endpoint}", flush=True)
        for arm in all_methods:
            for method in SCORE_NAMES:
                summary = score_summary(cohort, f"{arm}__{method}", draws if method == TOP5 else 0, SEED)
                row = {"endpoint": endpoint, "arm": arm, "aggregation": method, "n": summary["count"],
                       "patients": summary["patients"], "prevalence": summary["dr_prevalence"],
                       "bootstrap_valid": summary["bootstrap_valid_draws"]}
                for source, dest in (("roc_auc", "auc"), ("average_precision", "ap")):
                    row[dest] = summary[source]["value"]
                    row[f"{dest}_low"], row[f"{dest}_high"] = summary[source]["ci95"] or (None, None)
                row.update({f"auc_0_vs_{grade}": auc for grade, auc in summary["auc_level_0_vs_level"].items()})
                metrics.append(row)
        controls = [name for name in ("wrn", "wrn_quality", "dino_512_block6") if name in baselines]
        if len(arms) > 1 and len({name.split("__")[0] for name in arms}) == 1:
            controls.append(arms[0])
        for arm in arms:
            for baseline in controls:
                if arm == baseline:
                    continue
                paired = paired_summary(cohort, f"{baseline}__{TOP5}", f"{arm}__{TOP5}", draws, SEED)
                result = {"endpoint": endpoint, "arm": arm, "baseline": baseline, "n": paired["count"],
                          "bootstrap_valid": paired["bootstrap_valid_draws"]}
                for source, dest in (("roc_auc", "auc"), ("average_precision", "ap")):
                    delta = paired["delta_variant_minus_reference"][source]
                    result[f"delta_{dest}"] = delta["value"]
                    result[f"delta_{dest}_low"], result[f"delta_{dest}_high"] = delta["ci95"] or (None, None)
                pairs.append(result)
    pd.DataFrame(metrics).to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "paired_comparisons.csv", index=False)


def new_output(path):
    path = path.resolve()
    allowed = (ROOT / "results").resolve()
    if path == allowed or not path.is_relative_to(allowed):
        raise ValueError("Output must be a fresh subdirectory of results")
    path.mkdir(parents=True, exist_ok=False)
    return path


def prepare_extension(output):
    _, validation, _, pilot, hashes = load_inputs("extension", 250)
    output = new_output(output)
    validation.to_csv(output / "validation_used.csv", index=False)
    write_json(output / "cohort.json", {
        "seed": SEED, "eyes": len(validation), "patients": validation.patient_id.nunique(),
        "grades": validation.level.value_counts().sort_index().to_dict(),
        "pilot_patients_excluded": pilot.patient_id.nunique(), "selection": "severity stratified within original validation",
        "source_sha256": hashes, "manifest_sha256": sha256_file(output / "validation_used.csv"),
    })


def run(args):
    if args.scope == "smoke":
        budgets = ((Budget(8, 32, 128), Budget(8, 128, 128), Budget(8, 128, 512), Budget(16, 32, 512))
                   if args.dense_suite else (Budget(8, 32, 128),))
    else:
        budgets = DENSE if args.dense_suite else (Budget(args.references, args.patches, args.bank_size),)
    output = new_output(args.output)
    device = torch.device("cuda")
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the frozen FP16 extraction protocol")
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        reference, validation, full, pilot, hashes = load_inputs(args.scope, max(item.references for item in budgets))
        comparisons, baselines, score_hashes = historical_scores(full, pilot, validation)
        reference.to_csv(output / "reference_used.csv", index=False)
        validation.to_csv(output / "validation_used.csv", index=False)
        specs = [parse_config(config) for config in args.configs]
        stages = sorted({stage for combo, _ in specs for stage in combo})
        write_json(output / "run_config.json", {
            "scope": args.scope, "resolution": args.resolution, "configs": args.configs,
            "budgets": [asdict(budget) for budget in budgets], "seed": SEED, "weights": str(args.weights.resolve()),
            "weights_enum": WEIGHTS.name, "weights_url": WEIGHTS.url, "weights_sha256": args.weights_sha256,
            "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "gpu": torch.cuda.get_device_name(device), "preprocessing": "original JPEG crop_resize and ImageNet RGB",
            "batch_size": 1, "workers": args.workers, "precision": "CUDA FP16 features, FP32 distances",
            "query_chunk": QUERY_CHUNK, "memory_chunk": MEMORY_CHUNK, "bootstrap_draws": args.draws,
            "baseline_archives": baselines, "archive_sha256": {**hashes, **score_hashes}, "test_evaluated": False,
        })
        torch.cuda.reset_peak_memory_stats(device)
        started = start_timer(device)
        model = load_encoder(args.weights, args.weights_sha256, stages, device)
        load_time = elapsed_seconds(started, device)
        write_json(output / "encoder.json", {"parameter_counts": model.parameter_counts,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "feature_geometry": {stage: {**asdict(geometry), "channels": CHANNELS[stage],
                "neighborhood_receptive_field": geometry.receptive_field + 2 * geometry.stride,
                "native_shape_if_extracted": [CHANNELS[stage], args.resolution // geometry.stride, args.resolution // geometry.stride]}
                                 for stage, geometry in GEOMETRY.items()}, "extracted_stages": stages})
        with torch.inference_mode():
            cache, positions, extraction_time = collect_reference(
                model, reference, args.resolution, args.configs, budgets, args.workers, device, output,
            )
            banks, coverage, fit_time = fit_banks(reference, cache, positions, args.configs, budgets, device, output)
            del cache
            frame, resources = evaluate(model, validation, banks, args, device, output)
        frame = pd.concat([frame, comparisons], axis=1)
        frame.to_csv(output / "scores.csv", index=False)
        write_json(output / "reference_coverage.json", coverage)
        write_json(output / "resources.json", {**resources, "model_load_seconds": load_time,
            "reference_extraction_with_io_seconds": extraction_time, "bank_fit_and_save_seconds": fit_time})
        report_scores(frame, tuple(banks), baselines, args.draws, output)
        print(f"Saved {output}", flush=True)
    except Exception as error:
        write_json(output / "failure.json", {"type": type(error).__name__, "message": str(error),
                                             "scope": args.scope, "resolution": args.resolution})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    extension = command.add_parser("prepare-extension", help="Select 512 validation eyes outside the pilot patients")
    extension.add_argument("--output", type=Path, required=True)
    evaluation = command.add_parser("evaluate")
    evaluation.add_argument("--scope", choices=("smoke", "pilot", "extension", "full"), required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--weights", required=True, type=Path)
    evaluation.add_argument("--weights-sha256", default=CHECKPOINT_SHA256)
    evaluation.add_argument("--configs", choices=CONFIGS, nargs="+", default=INITIAL)
    evaluation.add_argument("--resolution", choices=RESOLUTIONS, default=512, type=int)
    evaluation.add_argument("--references", choices=(250, 1000, 2500), default=250, type=int)
    evaluation.add_argument("--patches", choices=PATCH_COUNTS, default=32, type=int)
    evaluation.add_argument("--bank-size", choices=(4096, 8192, 16384, 32768), default=4096, type=int)
    evaluation.add_argument("--dense-suite", action="store_true")
    evaluation.add_argument("--workers", type=int, default=2)
    evaluation.add_argument("--draws", type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare-extension":
        prepare_extension(args.output)
        return
    if args.draws is None:
        args.draws = 0 if args.scope == "smoke" else 1000
    if (args.workers < 0 or args.draws < (0 if args.scope == "smoke" else 2) or
            len(args.configs) != len(set(args.configs)) or args.weights_sha256 != CHECKPOINT_SHA256):
        parser.error("Expected unique configurations, a valid bootstrap count and official checkpoint hash")
    if args.dense_suite and (len(args.configs) != 1 or args.resolution != 512 or
                             (args.references, args.patches, args.bank_size) != (250, 32, 4096)):
        parser.error("The dense suite uses one representation at 512 pixels and its four predefined banks")
    run(args)


if __name__ == "__main__":
    main()
