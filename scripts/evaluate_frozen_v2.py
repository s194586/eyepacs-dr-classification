"""Validation-only follow-up experiments for the trained EyePACS V2 autoencoder."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.frozen_v2_evaluation import (
    METADATA, create_output, load_context, paired_summary, read_reference_scores, score_summary,
    validation_subset,
)
from src.frozen_v2_features import DISCREPANCY_METHODS, FEATURE_METHODS, run_features
from src.frozen_v2_residuals import BORDER_WIDTHS, run_border, run_patterns
from src.inpainting_experiment import SCORE_NAMES, project_path, sha256_file, write_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--checkpoint", type=Path, required=True)
    shared.add_argument("--output-dir", type=Path)
    shared.add_argument("--max-validation-samples", type=int, default=128, help="0 = full validation")
    shared.add_argument("--batch-size", type=int, default=1)
    shared.add_argument("--num-workers", type=int, default=2)
    shared.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    shared.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    shared.add_argument("--pattern-batch-size", type=int, default=2)
    shared.add_argument("--examples-per-level", type=int, default=1)
    shared.add_argument("--bootstrap-draws", type=int, default=1000, help="0 = point estimates only")
    shared.add_argument("--bootstrap-seed", type=int, default=42)
    shared.add_argument("--heatmap-vmax", type=float, help="Residual plot maximum (border=.15, patterns=.4)")

    commands = parser.add_subparsers(dest="experiment", required=True)
    commands.add_parser("border", parents=[shared], help="4 patterns and five scoring-only FOV erosions")
    patterns = commands.add_parser("patterns", parents=[shared], help="Paired 4 vs 16 shifted masks")
    patterns.add_argument("--baseline-report", type=Path, help="Archived full 4-pattern validation directory")
    patterns.add_argument("--difference-vmax", type=float, default=.4)
    patterns.add_argument("--include-stride-aligned", action="store_true",
                          help="Add a third variant with 16 patterns on fixed stride-aligned offsets")
    features = commands.add_parser("features", parents=[shared], help="Stages 2 and 3 of the frozen encoder")
    features.add_argument("--protocol", choices=("both", "full_rgb", "masked", "discrepancy"), default="both")
    features.add_argument("--v1-report", type=Path, help="Archived full V1 feature validation directory")
    features.add_argument("--reference-images", type=int, default=250, help="0 = all healthy training")
    features.add_argument("--patches-per-reference-image", type=int, default=32)
    features.add_argument("--max-memory-bank-size", type=int, default=4096)
    features.add_argument("--pool-kernel", type=int, default=3)
    features.add_argument("--knn-k", type=int, default=1)
    features.add_argument("--query-chunk-size", type=int, default=512)
    features.add_argument("--memory-chunk-size", type=int, default=4096)
    features.add_argument("--feature-heatmap-vmax", type=float, default=1.2)
    features.add_argument("--activation-vmax", type=float, default=1.5)
    features.add_argument("--discrepancy-vmax", type=float, default=.5)
    args = parser.parse_args(argv)
    if args.heatmap_vmax is None:
        args.heatmap_vmax = .4 if args.experiment == "patterns" else .15
    _validate_args(parser, args)
    return args


def _validate_args(parser, args):
    if min(args.max_validation_samples, args.num_workers, args.examples_per_level,
           args.bootstrap_draws, args.bootstrap_seed) < 0:
        parser.error("Sample, worker and example limits, bootstrap seed and draws must be nonnegative")
    if min(args.batch_size, args.pattern_batch_size) < 1 or not 0 < args.heatmap_vmax < np.inf:
        parser.error("Batch counts and finite heatmap scales must be positive")
    if args.experiment == "patterns" and not 0 < args.difference_vmax < np.inf:
        parser.error("Difference map scale must be finite and positive")
    if args.experiment == "features":
        if args.reference_images == 1 or args.reference_images < 0 or min(
            args.patches_per_reference_image, args.max_memory_bank_size, args.knn_k,
            args.query_chunk_size, args.memory_chunk_size, args.pool_kernel,
        ) < 1 or args.pool_kernel % 2 == 0 or not all(
            0 < limit < np.inf for limit in (args.activation_vmax, args.feature_heatmap_vmax, args.discrepancy_vmax)
        ):
            parser.error("Invalid healthy reference, pooling, kNN or feature heatmap settings")
        if args.protocol == "discrepancy" and args.v1_report:
            parser.error("The feature discrepancy variant does not use V1 reference distances")


def archived_reference(args, validation, used, provenance):
    if args.experiment == "patterns" and args.baseline_report:
        directory = project_path(args.baseline_report)
        metadata, scores = directory/"metrics.json", directory/"scores.csv"
        source = json.loads(metadata.read_text(encoding="utf-8"))
        if (source.get("scope") != "full-validation" or source.get("patterns") != 4
                or source.get("mask_groups") != 4 or source.get("test_evaluated") is not False
                or source.get("checkpoint_sha256") != provenance["checkpoint_sha256"]
                or source.get("checkpoint_epoch") != provenance["checkpoint_epoch"]):
            raise ValueError("Expected the full four-pattern report for the supplied V2 checkpoint")
        prefix, methods = "archived_4", SCORE_NAMES
        original = {name: {metric: source["scores"][name][metric]
                           for metric in ("roc_auc", "average_precision")} for name in methods}
    elif args.experiment == "features" and args.v1_report:
        directory = project_path(args.v1_report)
        metadata, scores = directory/"run_config.json", directory/"per_image_scores.csv"
        source = json.loads(metadata.read_text(encoding="utf-8"))
        data = source["data"]
        if (data.get("validation_smoke_subset") is not False or data.get("test_split_accessed") is not False
                or data.get("reference_split") != "healthy train only"):
            raise ValueError("Expected a full-validation, healthy-train-only V1 feature report")
        prefix, methods = "v1", FEATURE_METHODS
        original = pd.read_csv(directory/"comparison.csv").set_index("method").loc[
            list(methods), ["roc_auc", "average_precision"]
        ].to_dict("index")
    else:
        return None, {}
    matched = read_reference_scores(scores, validation, used, methods).add_prefix(f"{prefix}_")
    detail = {
        "path": str(directory), "report_sha256": sha256_file(metadata), "scores_sha256": sha256_file(scores),
        "checkpoint_sha256": source["checkpoint_sha256"], "full_validation_metrics": original,
    }
    if prefix == "archived_4":
        detail["archived_batch_settings"] = {key: source.get(key) for key in ("pattern_batch_size", "image_batch_size")}
    return matched, detail


def score_groups(experiment, details, archived):
    if experiment == "border":
        groups = {f"border_{width}px": SCORE_NAMES for width in BORDER_WIDTHS}
        pairs = [("border_0px", f"border_{width}px", SCORE_NAMES) for width in BORDER_WIDTHS[1:]]
    elif experiment == "patterns":
        groups = {f"patterns_{key}": SCORE_NAMES for key in details["measurements_per_retinal_pixel"]}
        pairs = [(before, after, SCORE_NAMES) for before, after in combinations(groups, 2)]
        if archived:
            groups["archived_4"] = SCORE_NAMES
            pairs.append(("archived_4", "patterns_4", SCORE_NAMES))
    else:
        groups = {name: DISCREPANCY_METHODS if name == "discrepancy" else FEATURE_METHODS
                  for name in details["protocols"]}
        pairs = [("full_rgb", "masked", FEATURE_METHODS)] if len(groups) == 2 else []
        if archived:
            pairs.extend(("v1", name, FEATURE_METHODS) for name in groups)
            groups["v1"] = FEATURE_METHODS
    return groups, pairs


def save_pattern_variants(output, frame, report):
    for key, coverage in report["measurements_per_retinal_pixel"].items():
        name = f"patterns_{key}"
        destination = output/name
        destination.mkdir()
        fields = (*SCORE_NAMES, "coverage_fraction", "min_retinal_coverage", "max_retinal_coverage")
        columns = {f"{name}_{field}": field for field in fields}
        frame.loc[:, [*METADATA, *columns]].rename(columns=columns).to_csv(destination/"scores.csv", index=False)
        write_json(destination/"metrics.json", {
            "scope": report["scope"], "validation_count": report["validation_count"],
            "validation_dr_prevalence": report["validation_dr_prevalence"], "test_evaluated": False,
            "patterns": coverage*4, "measurements_per_retinal_pixel": coverage,
            "mask_schedule": "stride-aligned" if key == "16_aligned" else "original",
            "inference_seconds": report["inference_seconds"][key],
            "mean_residual": report["mean_residual"][key], "scores": report["scores"][name],
        })


def main(argv=None):
    args = parse_args(argv)
    model, labels, device, config, provenance = load_context(args.checkpoint, args.device, args.num_workers)
    validation, used = validation_subset(labels, args.max_validation_samples, config["seed"])
    matched, archive = archived_reference(args, validation, used, provenance)
    if args.experiment == "border" and config["image_size"] != 512:
        raise ValueError("Border widths are specified for the 512-pixel checkpoint")
    compare_aligned = args.experiment == "patterns" and args.include_stride_aligned
    if compare_aligned and config["patch_size"] != 32:
        raise ValueError("The stride-aligned mask schedule requires 32-pixel masks")
    output = create_output("patterns_stride_aligned" if compare_aligned else args.experiment, args.output_dir)
    run_config = {
        **provenance, "experiment": args.experiment, "checkpoint_config": config,
        "effective_amp": args.amp and device.type == "cuda", "preprocessing": "crop_resize",
        "validation_subset_seed": config["seed"], "bootstrap_unit": "patient_id",
        "score_patch_min_fov_fraction": .5,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit_learn": sklearn.__version__, "opencv": cv2.__version__,
                     "cuda_runtime": torch.version.cuda,
                     "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "archived_reference": archive,
        "scope": "full-validation" if len(used) == len(validation) else "validation-subset",
        "full_validation_count": len(validation), "validation_count": len(used), "test_evaluated": False,
    }
    write_json(output/"run_config.json", run_config)
    used.to_csv(output/"validation_used.csv", index=False)
    print(f"{args.experiment}: {len(used)}/{len(validation)} validation images on {device}", flush=True)
    if args.experiment == "border":
        frame, detail = run_border(model, used, device, config, args, output)
    elif args.experiment == "patterns":
        frame, detail = run_patterns(model, used, device, config, args, output)
    else:
        frame, detail = run_features(model, labels, used, device, config, args, output)
    if not frame.image.equals(used.image):
        raise RuntimeError("Evaluation did not preserve the ordered validation image list")
    if matched is not None:
        frame = pd.concat([frame, matched], axis=1)
    frame.to_csv(output/"scores.csv", index=False)
    groups, pairs = score_groups(args.experiment, detail, archive)
    stats_args = (args.bootstrap_draws, args.bootstrap_seed)
    report = {**detail, "scope": run_config["scope"], "validation_count": len(used),
              "validation_dr_prevalence": used.binary_label.mean(), "test_evaluated": False,
              "scores": {group: {name: score_summary(frame, f"{group}_{name}", *stats_args)
                                 for name in methods} for group, methods in groups.items()},
              "paired_comparisons": [paired_summary(frame, f"{before}_{name}", f"{after}_{name}", *stats_args)
                                     for before, after, methods in pairs for name in methods]}
    write_json(output/"metrics.json", report)
    if compare_aligned:
        save_pattern_variants(output, frame, report)
    print(f"Saved {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
