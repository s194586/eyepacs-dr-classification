"""Evaluate official frozen DINO patch features with the archived WideResNet protocol."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dino_patch_anomaly import (
    DINORetinalDataset, ENCODERS, FINAL_BLOCK, INTERMEDIATE_BLOCK, MEAN, PATCHES_PER_REFERENCE,
    REPRESENTATIONS, RESOLUTIONS, STD, WIDTH, download_snapshot, extract_positions, load_encoder,
    prepare_patch_grid, render_patch_heatmap, sample_positions, validate_cohorts,
)
from src.feature_anomaly import fit_local_memory_reference
from src.frozen_v2_evaluation import (
    METADATA, elapsed_seconds, metadata_row, paired_summary, read_reference_scores, save_map_panels,
    score_summary, start_timer,
)
from src.inpainting_experiment import bounded_subset, sha256_file, split_digest, validate_splits, write_json
from src.pretrained_patch_anomaly import SCORE_NAMES, score_patches

SEED = 42
BANK_SIZE = 4096
TOP5 = "local_knn_top5pct_mean"
GLOBAL = "exploratory_final_cls_1nn"
REFERENCE_COUNT = 250
VALIDATION_COUNT = 5268
PILOT_COUNT = 128
RAW = ROOT / "data/eyepacs_raw/train"
V2 = ROOT / "results/autoencoder_v2/full_512_seed42_01"
WRN = ROOT / "results/pretrained_patch_anomaly"
BASELINE = WRN / "full_patchcore_random_20261125T020112_684100Z"
PILOT = WRN / "pilot_patchcore_random_20261125T011032_865230Z"
QUERY_CHUNK = 512
MEMORY_CHUNK = 4096
HEATMAP_MAX = 1.4


def read_frame(path):
    return pd.read_csv(path, dtype={"image": str, "patient_id": str})


def load_inputs(scope: str):
    split_path = V2 / "split_manifest.csv"
    config_path = V2 / "config.json"
    reference_path = BASELINE / "reference_used.csv"
    full_path = BASELINE / "validation_used.csv"
    pilot_path = PILOT / "validation_used.csv"
    score_path = BASELINE / "scores.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    labels = ROOT / "data/eyepacs_raw/trainLabels.csv"
    original = validate_splits(read_frame(split_path))
    if (split_digest(original) != config["split_sha256"] or sha256_file(labels) != config["labels_sha256"]
            or config["seed"] != SEED or config["mask_threshold"] != 0.02):
        raise ValueError("Archived EyePACS split or preprocessing metadata has changed")
    full = original.loc[original.split.eq("val"), METADATA].reset_index(drop=True)
    reference, archived_full = validate_cohorts(original, read_frame(reference_path), read_frame(full_path))
    _, pilot = validate_cohorts(original, reference, read_frame(pilot_path))
    expected_pilot = (94, 9, 19, 3, 3)
    if (len(reference), len(full), len(pilot)) != (REFERENCE_COUNT, VALIDATION_COUNT, PILOT_COUNT):
        raise ValueError("Reference or validation cohort has an unexpected size")
    if not full.equals(archived_full) or tuple(pilot.level.value_counts().sort_index()) != expected_pilot:
        raise ValueError("The archived WideResNet validation identities or pilot composition changed")
    used = full if scope == "full" else pilot
    if scope == "smoke":
        reference = reference.iloc[:8].reset_index(drop=True)
        used = bounded_subset(pilot, 8, SEED)
    scores = read_reference_scores(score_path, full, used, SCORE_NAMES).add_prefix("wrn_")
    provenance = {str(path.relative_to(ROOT)): sha256_file(path) for path in (
        split_path, config_path, labels, reference_path, full_path, pilot_path, score_path,
    )}
    return reference, used, scores, config["mask_threshold"], provenance


def make_loader(frame, resolution, mask_threshold, workers):
    return DataLoader(
        DINORetinalDataset(frame, RAW, resolution, mask_threshold),
        batch_size=1, shuffle=False, num_workers=workers, pin_memory=True,
        generator=torch.Generator().manual_seed(SEED),
    )


def extract(encoder, batch, representations, device):
    rgb = batch["image"].to(device, non_blocking=True)
    fov = batch["valid_mask"].to(device, non_blocking=True)
    rgb, eligible = prepare_patch_grid(rgb, fov, encoder.spec.patch_size)
    if not eligible.any():
        raise ValueError(f"No eligible retinal patches for {batch['image_name'][0]}")
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        features, cls = encoder(rgb, representations)
    if not all(torch.isfinite(x).all() for x in (*features.values(), cls)):
        raise FloatingPointError(f"Nonfinite frozen features for {batch['image_name'][0]}")
    return features, eligible, cls, fov


def fit_banks(encoder, reference, args, mask_threshold, device, output):
    rng = np.random.default_rng(SEED)
    candidates = {name: [] for name in args.representations}
    cls_candidates, cells, coordinates = [], [], []
    start = start_timer(device)
    loader = make_loader(reference, args.resolution, mask_threshold, args.workers)
    for batch in tqdm(loader, desc="Healthy references", unit="eye"):
        features, eligible, cls, _ = extract(encoder, batch, args.representations, device)
        positions = sample_positions(eligible[0], rng)
        coordinates.append(positions.cpu().numpy())
        cells.append(int(eligible.sum().item()))
        for name, embedding in features.items():
            candidates[name].append(extract_positions(embedding[0], positions))
        cls_candidates.append(cls.cpu().numpy())
    extract_seconds = elapsed_seconds(start, device)
    bank_size = 128 if args.scope == "smoke" else BANK_SIZE
    start = start_timer(device)
    references = {name: fit_local_memory_reference(np.concatenate(values), maximum_size=bank_size, seed=SEED)
                  for name, values in candidates.items()}
    references[GLOBAL] = fit_local_memory_reference(np.concatenate(cls_candidates),
                                                    maximum_size=len(reference), seed=SEED)
    fit_seconds = elapsed_seconds(start, device)
    reference.assign(eligible_cells=cells).to_csv(output / "reference_used.csv", index=False)
    pd.DataFrame(np.stack(coordinates), index=pd.Index(reference.image, name="image")).to_csv(
        output / "reference_patch_indices.csv",
    )
    for name, model in references.items():
        np.savez_compressed(output / f"bank_{name}.npz", vectors=model.memory_bank,
                            channel_mean=model.standardizer.mean, channel_scale=model.standardizer.scale)
    return references, {
        "reference_extraction_with_io_seconds": extract_seconds, "bank_fit_seconds": fit_seconds,
        "reference_eye_count": len(reference), "reference_patient_count": reference.patient_id.nunique(),
        "bank_size": bank_size, "local_candidates": len(reference) * PATCHES_PER_REFERENCE,
        "bank_layouts": {name: list(model.memory_bank.shape) for name, model in references.items()},
    }


def evaluate(encoder, used, banks, args, mask_threshold, device, output):
    memory = {name: torch.from_numpy(bank.memory_bank).to(device) for name, bank in banks.items()}
    seen, rows = set(), []
    inference_seconds = scoring_seconds = 0.0
    wall_start = start_timer(device)
    loader = make_loader(used, args.resolution, mask_threshold, args.workers)
    for batch in tqdm(loader, desc="Validation only", unit="eye"):
        start = start_timer(device)
        features, eligible, cls, fov = extract(encoder, batch, args.representations, device)
        inference_seconds += elapsed_seconds(start, device)
        start = start_timer(device)
        maps = {}
        row = {**metadata_row(batch, 0), "eligible_cells": int(eligible.sum().item())}
        for name, embedding in features.items():
            scores, maps[name] = score_patches(embedding, eligible, banks[name], memory[name],
                                               QUERY_CHUNK, MEMORY_CHUNK)
            row.update({f"{name}_{score}": float(value.item()) for score, value in scores.items()})
        cls_scores, _ = score_patches(cls[:, :, None, None], torch.ones_like(eligible[:, :1, :1]),
                                      banks[GLOBAL], memory[GLOBAL], QUERY_CHUNK, MEMORY_CHUNK)
        row[GLOBAL] = float(cls_scores["local_knn_max"].item())
        scoring_seconds += elapsed_seconds(start, device)
        rows.append(row)

        if row["level"] not in seen:
            seen.add(row["level"])
            filename = output / "examples" / f"grade_{row['level']}_{row['image']}"
            original = batch["image"][0].permute(1, 2, 0).numpy()
            panels, arrays = [], {}
            for name, values in maps.items():
                heatmap = render_patch_heatmap(values[0], fov[0, 0], encoder.spec.patch_size).cpu().numpy()
                panels.append((f"{name} DINO 1-NN", heatmap, HEATMAP_MAX))
                arrays[f"{name}_pixel_heatmap"] = heatmap
                arrays[f"{name}_patch_distance"] = values[0].cpu().numpy()
            save_map_panels(filename.with_suffix(".png"), original, panels)
            np.savez_compressed(filename.with_suffix(".npz"), **arrays,
                                eligible=eligible[0].cpu().numpy(), fov=fov[0, 0].cpu().numpy())

    frame = pd.DataFrame(rows)
    if not frame[METADATA].equals(used[METADATA]):
        raise ValueError("Scored images or metadata differ from the required validation manifest")
    if not np.isfinite(frame.drop(columns=METADATA).to_numpy(dtype=float)).all():
        raise FloatingPointError("Validation scores must all be finite")
    seconds = elapsed_seconds(wall_start, device)
    return frame, {
        "validation_wall_with_io_and_maps_seconds": seconds,
        "extraction_seconds": inference_seconds, "local_and_global_knn_seconds": scoring_seconds,
        "compute_ms_per_eye": 1000 * (inference_seconds + scoring_seconds) / len(frame),
        "validation_eyes": len(frame), "validation_patients": frame.patient_id.nunique(),
        "eligible_cell_min_median_max": [frame.eligible_cells.min(), frame.eligible_cells.median(), frame.eligible_cells.max()],
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "max_knn_distance_block_bytes": 4 * QUERY_CHUNK * banks[args.representations[0]].memory_bank.shape[0],
    }


def ranking_reports(frame, representations, draws):
    score_names = [f"{rep}_{score}" for rep in representations for score in SCORE_NAMES] + [GLOBAL]
    wrn_names = [f"wrn_{score}" for score in SCORE_NAMES]
    anchors = {score: f"wrn_{score.split('_', 1)[1]}" for score in score_names if score != GLOBAL}
    anchors[GLOBAL] = f"wrn_{TOP5}"
    reports, rows = {}, []
    for endpoint, cohort in (("dr_1_to_4", frame), ("dr_2_to_4", frame.loc[frame.level.ne(1)])):
        print(f"Patient bootstrap {endpoint} ({draws} draws)", flush=True)
        summaries = {score: score_summary(cohort, score, draws, SEED) for score in (*wrn_names, *score_names)}
        paired = {score: paired_summary(cohort, anchors[score], score, draws, SEED) for score in score_names}
        reports[endpoint] = {
            "images": len(cohort), "patients": cohort.patient_id.nunique(), "prevalence": cohort.binary_label.mean(),
            "grade_counts": cohort.level.value_counts().sort_index().to_dict(), "scores": summaries, "paired_vs_wrn": paired,
        }
        for score, summary in summaries.items():
            pair = paired.get(score)
            row = {"endpoint": endpoint, "score": score, "images": summary["count"], "patients": summary["patients"],
                   "prevalence": summary["dr_prevalence"], "reference": anchors.get(score, ""),
                   "bootstrap_valid": summary["bootstrap_valid_draws"]}
            for metric, label in (("roc_auc", "auc"), ("average_precision", "ap")):
                row[label] = summary[metric]["value"]
                row[f"{label}_low"], row[f"{label}_high"] = summary[metric]["ci95"] or (None, None)
                if pair:
                    diff = pair["delta_variant_minus_reference"][metric]
                    row[f"delta_{label}"] = diff["value"]
                    row[f"delta_{label}_low"], row[f"delta_{label}_high"] = diff["ci95"] or (None, None)
            row.update({f"auc_0_vs_{grade}": auc for grade, auc in summary["auc_level_0_vs_level"].items()})
            rows.append(row)
    return reports, pd.DataFrame(rows)


def new_results_dir(path):
    output = path.resolve()
    expected_results = (ROOT / "results").resolve()
    if output == expected_results or not output.is_relative_to(expected_results):
        raise ValueError("Use a fresh subdirectory of the repository's results directory")
    output.mkdir(parents=True, exist_ok=False)
    return output


def compare_saved_scores(args):
    _, validation, _, _, _ = load_inputs(args.scope)
    scores = validation.copy()
    sources = {}
    for role, path, representation in (
        ("baseline", args.baseline, args.baseline_representation),
        ("candidate", args.candidate, args.candidate_representation),
    ):
        column = f"{representation}_{TOP5}"
        scores[role] = read_reference_scores(path, validation, validation, (column,))[column]
        sources[role] = {"path": str(path.resolve()), "sha256": sha256_file(path), "score": column}
    report = {
        "cohort": args.scope, "sources": sources, "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_seed": SEED,
        "dr_1_to_4": paired_summary(scores, "baseline", "candidate", args.bootstrap_draws, SEED),
        "dr_2_to_4": paired_summary(scores.loc[scores.level.ne(1)], "baseline", "candidate",
                                   args.bootstrap_draws, SEED),
    }
    output = new_results_dir(args.output)
    write_json(output / "paired_top5.json", report)
    print(f"Saved {output / 'paired_top5.json'}")


def run(args):
    output = new_results_dir(args.output)
    device = torch.device("cuda")
    spec = ENCODERS[args.model]
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the archived FP16 AMP protocol")
        torch.manual_seed(SEED)
        torch.set_float32_matmul_precision("highest")
        reference, validation, wrn, mask_threshold, hashes = load_inputs(args.scope)
        validation.to_csv(output / "validation_used.csv", index=False)
        padded = args.resolution + (-args.resolution % spec.patch_size)
        from transformers import __version__ as transformers_version

        write_json(output / "run_config.json", {
            "scope": args.scope, "model": args.model, "official_checkpoint": asdict(spec),
            "weight_directory": str(args.weights.resolve()), "torch": str(torch.__version__),
            "transformers": transformers_version, "gpu": torch.cuda.get_device_name(device),
            "resolution": args.resolution, "model_input": [padded, padded],
            "spatial_grid": [padded // spec.patch_size, padded // spec.patch_size],
            "representations": args.representations, "block_indices_one_based": [INTERMEDIATE_BLOCK, FINAL_BLOCK],
            "channels": {"intermediate": WIDTH, "final": WIDTH, "combined": 2 * WIDTH},
            "normalization": {"rgb_mean": MEAN, "rgb_std": STD, "feature": "healthy-train channel standardization + L2"},
            "preprocessing": "raw EyePACS crop_resize", "image_dir": str(RAW),
            "fov": "largest connected foreground with holes filled; require entire pixel patch in FOV",
            "fov_threshold": mask_threshold, "patches_per_eye": PATCHES_PER_REFERENCE, "seed": SEED,
            "bank_selection": "uniform without replacement", "knn": "exact Euclidean 1-NN",
            "attention": "SDPA", "precision": "CUDA FP16 autocast; FP32 feature standardization and kNN",
            "batch_size": 1, "workers": args.workers, "query_chunk": QUERY_CHUNK, "memory_chunk": MEMORY_CHUNK,
            "main_score": TOP5, "bootstrap_draws": args.bootstrap_draws, "archive_input_sha256": hashes,
            "test_evaluated": False,
        })
        torch.cuda.reset_peak_memory_stats(device)
        start = start_timer(device)
        encoder = load_encoder(spec, args.weights, device)
        load_seconds = elapsed_seconds(start, device)
        with torch.inference_mode():
            banks, bank_stats = fit_banks(encoder, reference, args, mask_threshold, device, output)
            scored, inference_stats = evaluate(encoder, validation, banks, args, mask_threshold, device, output)
        frame = pd.concat([scored, wrn], axis=1)
        frame.to_csv(output / "scores.csv", index=False)
        write_json(output / "resources.json", {**bank_stats, **inference_stats, "model_load_seconds": load_seconds})
        metrics, summary = ranking_reports(frame, args.representations, args.bootstrap_draws)
        summary.to_csv(output / "comparison.csv", index=False)
        write_json(output / "metrics.json", metrics)
        print(f"Saved {output}", flush=True)
    except Exception as error:
        write_json(output / "failure.json", {"error": type(error).__name__, "message": str(error),
                                            "model": args.model, "scope": args.scope, "resolution": args.resolution})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    download = actions.add_parser("download", help="Acquire and verify the exact official checkpoint")
    evaluate_cmd = actions.add_parser("evaluate", help="Fit a healthy bank and score only the requested validation cohort")
    compare_cmd = actions.add_parser("compare", help="Pair two saved DINO top-five-percent validation score archives")
    for action in (download, evaluate_cmd):
        action.add_argument("--model", choices=ENCODERS, default="dinov3")
        action.add_argument("--output", type=Path, required=True)
    evaluate_cmd.add_argument("--scope", choices=("smoke", "pilot", "full"), required=True)
    evaluate_cmd.add_argument("--weights", type=Path, required=True)
    evaluate_cmd.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=512)
    evaluate_cmd.add_argument("--representations", nargs="+", choices=REPRESENTATIONS, default=["final"])
    evaluate_cmd.add_argument("--workers", type=int, default=2)
    evaluate_cmd.add_argument("--bootstrap-draws", type=int)
    compare_cmd.add_argument("--scope", choices=("pilot", "full"), required=True)
    compare_cmd.add_argument("--baseline", type=Path, required=True)
    compare_cmd.add_argument("--candidate", type=Path, required=True)
    compare_cmd.add_argument("--baseline-representation", choices=REPRESENTATIONS, required=True)
    compare_cmd.add_argument("--candidate-representation", choices=REPRESENTATIONS, required=True)
    compare_cmd.add_argument("--bootstrap-draws", type=int, default=1000)
    compare_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "download":
        download_snapshot(ENCODERS[args.model], args.output)
        print(f"Verified {args.model} checkpoint in {args.output}")
        return
    if args.command == "compare":
        if args.bootstrap_draws < 2:
            parser.error("A paired comparison requires at least two patient bootstrap draws")
        compare_saved_scores(args)
        return
    if args.workers < 0 or len(set(args.representations)) != len(args.representations):
        parser.error("Use unique representations and a nonnegative worker count")
    if args.bootstrap_draws is None:
        args.bootstrap_draws = 0 if args.scope == "smoke" else 1000
    if args.bootstrap_draws < 0 or (args.scope != "smoke" and args.bootstrap_draws < 2):
        parser.error("Pilot and full validation require at least two patient bootstrap draws")
    run(args)


if __name__ == "__main__":
    main()
