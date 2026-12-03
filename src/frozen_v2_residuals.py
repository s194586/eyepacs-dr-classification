"""Scoring-mask sensitivity and paired shifted-mask comparisons for frozen V2."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

from src.frozen_v2_evaluation import (
    describe, elapsed_seconds, metadata_row, save_map_panels, start_timer,
)
from src.inpainting_anomaly import STRIDE_ALIGNED_OFFSETS, aggregate_scores, masked_reconstruction
from src.inpainting_experiment import SCORE_NAMES, make_loader


BORDER_WIDTHS = (0, 8, 16, 24, 32)


def reconstruct(model, images, valid, config, args, patterns, mask_schedule="original"):
    return masked_reconstruction(
        model, images, valid, patch_size=config["patch_size"], patterns=patterns,
        pattern_batch_size=args.pattern_batch_size, seed=config["seed"],
        use_amp=args.amp, score_patch_size=config["score_patch_size"], top_k=config["top_k"],
        mask_schedule=mask_schedule,
    )


def distance_inside_fov(valid):
    """Distances to the nearest background pixel, including outside the frame."""
    distance = distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    return distance.astype(np.float32)


def border_scores(result, valid, distance, widths, patch_size, top_k):
    """Score progressively smaller regions of one unchanged reconstruction."""
    residual = result["anomaly_map"]
    total_area = valid.flatten(1).sum(1)
    total_error = torch.where(valid, residual, 0).flatten(1).sum(1)
    variants = {}
    for width in widths:
        retained = valid & (distance > width)
        excluded = valid & ~retained
        excluded_area = excluded.flatten(1).sum(1)
        excluded_error = torch.where(excluded, residual, 0).flatten(1).sum(1)
        scores = result["scores"] if width == 0 else aggregate_scores(
            residual, result["coverage"], retained, patch_size, top_k, allow_empty_region=True,
        )
        variants[width] = {
            **scores, "excluded_pixels": excluded_area, "excluded_residual_sum": excluded_error,
            "area_excluded_fraction": excluded_area / total_area,
            "residual_excluded_fraction": torch.where(total_error > 0, excluded_error / total_error, torch.nan),
        }
    return variants, total_area, total_error


@torch.inference_mode()
def run_border(model, used, device, config, args, output):
    if config["image_size"] != 512:
        raise ValueError("Border widths are specified for the 512-pixel checkpoint")
    loader = make_loader(used, config, batch_size=args.batch_size)
    rows, example_counts = [], {}
    for batch in tqdm(loader, desc="Border sensitivity", unit="batch"):
        images, valid = batch["image"].to(device), batch["valid_mask"].to(device)
        distance = np.stack([distance_inside_fov(field[0].numpy()) for field in batch["valid_mask"]])
        result = reconstruct(model, images, valid, config, args, patterns=4)
        variants, area, error = border_scores(
            result, valid, torch.from_numpy(distance[:, None]).to(device), BORDER_WIDTHS,
            config["score_patch_size"], config["top_k"],
        )
        table = {f"border_{width}px_{name}": values.cpu().numpy()
                 for width, scores in variants.items() for name, values in scores.items()}
        table.update(retinal_pixels=area.cpu().numpy(), total_residual_sum=error.cpu().numpy())
        for i in range(len(images)):
            row = metadata_row(batch, i)
            rows.append({**row, **{name: values[i] for name, values in table.items()}})
            level = row["level"]
            if example_counts.get(level, 0) < args.examples_per_level:
                example_counts[level] = example_counts.get(level, 0)+1
                original = batch["image"][i].permute(1, 2, 0).numpy()
                residual = result["anomaly_map"][i, 0].cpu().numpy()
                directory = output/"examples"
                name = row["image"]
                panels = [(f"Border {width} px", np.where(distance[i] > width, residual, np.nan),
                           args.heatmap_vmax) for width in BORDER_WIDTHS]
                save_map_panels(directory/f"{name}.png", original, panels)
                np.savez_compressed(directory/f"{name}.npz", residual=residual,
                                    distance_inside_fov=distance[i], fov=distance[i] > 0)
    frame = pd.DataFrame(rows)
    erosion = {}
    for width in BORDER_WIDTHS:
        region = f"border_{width}px"
        area_fraction, error_fraction = f"{region}_area_excluded_fraction", f"{region}_residual_excluded_fraction"
        erosion[region] = {
            "area_excluded_fraction": describe(frame[area_fraction]),
            "residual_excluded_fraction": describe(frame[error_fraction]),
            "pooled_area_excluded_fraction": frame[f"{region}_excluded_pixels"].sum()/frame.retinal_pixels.sum(),
            "pooled_residual_excluded_fraction": (
                frame[f"{region}_excluded_residual_sum"].sum()/frame.total_residual_sum.sum()
                if frame.total_residual_sum.sum() > 0 else None
            ),
            "by_level": {level: {key: describe(group[column]) for key, column in (
                ("area_excluded_fraction", area_fraction), ("residual_excluded_fraction", error_fraction),
            )} for level, group in frame.groupby("level")},
        }
    detail = {"patterns": 4, "mask_groups": 4, "border_widths_px": BORDER_WIDTHS,
              "optic_disc_exclusion": "deferred_no_verified_localizer", "erosion": erosion}
    return frame, detail


def seam_contrast(residual, valid, patch_size):
    """Adjacent residual jump on unshifted grid lines minus jumps one pixel aside."""
    count = residual.new_zeros(len(residual))
    total = torch.zeros_like(count)
    for values, mask in ((residual, valid), (residual.transpose(-1, -2), valid.transpose(-1, -2))):
        positions = torch.arange(mask.shape[-1], device=mask.device)
        seams = positions[(positions % patch_size == 0) & (positions >= 2) & (positions < mask.shape[-1]-1)]
        a, b, c, d = (values[..., seams+offset] for offset in (-2, -1, 0, 1))
        selected = mask[..., seams-2] & mask[..., seams-1] & mask[..., seams] & mask[..., seams+1]
        excess = (b-c).abs() - ((a-b).abs() + (c-d).abs())/2
        total += torch.where(selected, excess, 0).flatten(1).sum(1)
        count += selected.flatten(1).sum(1)
    return torch.where(count > 0, total/count, torch.nan)


def residual_map_differences(first, second, valid):
    """Compare matched retinal pixels in two residual maps."""
    count = valid.flatten(1).sum(1)
    a, b = (torch.where(valid, values, 0).flatten(1) for values in (first, second))
    diff = a-b
    ac, bc = (torch.where(valid.flatten(1), values - (values.sum(1)/count)[:, None], 0)
              for values in (a, b))
    corr = (ac*bc).sum(1)/(ac.norm(dim=1)*bc.norm(dim=1))
    return {
        "residual_map_mae": diff.abs().sum(1)/count,
        "residual_map_rmse": (diff.square().sum(1)/count).sqrt(),
        "residual_map_pearson_r": corr.clamp(-1, 1),
    }


def paired_map_statistics(first, second, valid, patch_size):
    return {
        **residual_map_differences(first, second, valid),
        "patterns_4_grid_seam_contrast": seam_contrast(first, valid, patch_size),
        "patterns_16_grid_seam_contrast": seam_contrast(second, valid, patch_size),
    }


@torch.inference_mode()
def run_patterns(model, used, device, config, args, output):
    loader = make_loader(used, config, batch_size=args.batch_size)
    rows, example_counts = [], {}
    variants = {4: (4, "original"), 16: (16, "original")}
    if args.include_stride_aligned:
        variants["16_aligned"] = (16, "stride-aligned")
    keys = tuple(variants)
    times = {key: [] for key in keys}
    pairs = tuple(combinations(keys, 2))
    batch_counts = []
    for batch_index, batch in enumerate(tqdm(loader, desc="Paired masks", unit="batch")):
        images, valid = batch["image"].to(device), batch["valid_mask"].to(device)
        if not batch_index:
            for patterns, schedule in variants.values():
                reconstruct(model, images, valid, config, args, patterns, schedule)
        results = {}
        batch_counts.append(len(images))
        turn = batch_index % len(keys)
        for key in keys[turn:] + keys[:turn]:
            patterns, schedule = variants[key]
            start = start_timer(device)
            result = reconstruct(model, images, valid, config, args, patterns, schedule)
            times[key].append(elapsed_seconds(start, device))
            if not torch.all(result["coverage"][valid] == patterns//4):
                raise RuntimeError(f"{key}: expected exactly {patterns//4} measurements per valid pixel")
            results[key] = result
        maps = {key: result["anomaly_map"] for key, result in results.items()}
        stats = paired_map_statistics(maps[4], maps[16], valid, config["patch_size"])
        extra_map_columns = {}
        for before, after in pairs[1:]:
            pair = f"{before}_vs_{after}"
            differences = residual_map_differences(maps[before], maps[after], valid)
            extra_map_columns[pair] = tuple(differences)
            stats.update({f"{pair}_{name}": values for name, values in differences.items()})
        if args.include_stride_aligned:
            stats["patterns_16_aligned_grid_seam_contrast"] = seam_contrast(
                maps["16_aligned"], valid, config["patch_size"],
            )
        table = {name: values.cpu().numpy() for name, values in stats.items()}
        table.update({f"patterns_{p}_{name}": results[p]["scores"][name].cpu().numpy()
                      for p in times for name in SCORE_NAMES})
        for i in range(len(images)):
            row = metadata_row(batch, i)
            if args.include_stride_aligned:
                for key, (patterns, _) in variants.items():
                    row.update({f"patterns_{key}_coverage_fraction": 1.0,
                                f"patterns_{key}_min_retinal_coverage": patterns//4,
                                f"patterns_{key}_max_retinal_coverage": patterns//4})
            rows.append({**row, **{name: values[i] for name, values in table.items()}})
            level = row["level"]
            if example_counts.get(level, 0) < args.examples_per_level:
                example_counts[level] = example_counts.get(level, 0)+1
                a, b = maps[4][i, 0].cpu().numpy(), maps[16][i, 0].cpu().numpy()
                directory = output/"examples"
                name = row["image"]
                panels = [
                    ("4 patterns", a, args.heatmap_vmax), ("16 patterns", b, args.heatmap_vmax),
                    ("Absolute difference", np.abs(a-b), args.difference_vmax),
                ]
                arrays = {"residual_4": a, "residual_16": b,
                          **{f"coverage_{key}": results[key]["coverage"][i, 0].cpu().numpy() for key in keys}}
                if args.include_stride_aligned:
                    c = maps["16_aligned"][i, 0].cpu().numpy()
                    panels.insert(2, ("16 stride-aligned", c, args.heatmap_vmax))
                    panels.append(("4 vs 16 aligned absolute diff", np.abs(a-c), min(.04, args.difference_vmax)))
                    arrays["residual_16_aligned"] = c
                save_map_panels(directory/f"{name}.png", batch["image"][i].permute(1, 2, 0).numpy(), panels)
                np.savez_compressed(directory/f"{name}.npz", **arrays)
    frame = pd.DataFrame(rows)
    pd.DataFrame({"images": batch_counts, **{f"patterns_{p}_seconds": times[p] for p in times}}).to_csv(
        output/"timings.csv", index=False,
    )
    detail = {
        "measurements_per_retinal_pixel": {key: variants[key][0]//4 for key in keys},
        "mask_groups": 4, "nominal_mask_fraction_per_pattern": .25,
        "inference_seconds": {p: {"total": sum(times[p]), "per_image": sum(times[p])/len(frame),
                                  "mask_and_scoring_included": True} for p in times},
        "inference_time_ratio_16_over_4": sum(times[16])/sum(times[4]),
        "mean_residual": {p: describe(frame[f"patterns_{p}_mean"]) for p in times},
        "map_stability": {
            name: describe(frame[name]) for name in stats
            if name.startswith("residual_map_") or name in ("patterns_4_grid_seam_contrast",
                                                           "patterns_16_grid_seam_contrast")
        },
        "seam_contrast_delta_16_minus_4": describe(
            frame["patterns_16_grid_seam_contrast"]-frame["patterns_4_grid_seam_contrast"]
        ),
    }
    if args.include_stride_aligned:
        detail.update(
            stride_aligned_cycle_offsets_yx=STRIDE_ALIGNED_OFFSETS,
            inference_time_ratio_16_aligned_over_4=sum(times["16_aligned"])/sum(times[4]),
            map_stability_by_pair={
                "4_vs_16": {key: value for key, value in detail["map_stability"].items()
                            if key.startswith("residual_map_")},
                **{pair: {name: describe(frame[f"{pair}_{name}"]) for name in names}
                   for pair, names in extra_map_columns.items()},
            },
            aligned_unshifted_grid_seam_contrast=describe(frame["patterns_16_aligned_grid_seam_contrast"]),
        )
    return frame, detail
