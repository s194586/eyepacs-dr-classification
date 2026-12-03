"""V2 feature protocols using the frozen encoder and the V1 references."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from tqdm import tqdm

from src.feature_anomaly import (
    combine_local_feature_maps, extract_encoder_feature_maps, fit_local_memory_reference,
    fit_regularized_mahalanobis, sample_masked_local_embeddings, score_local_feature_maps,
)
from src.feature_visualization import save_feature_anomaly_example
from src.frozen_v2_evaluation import (
    METADATA, describe, elapsed_seconds, metadata_row, save_map_panels, start_timer,
)
from src.frozen_v2_residuals import reconstruct
from src.inpainting_dataset import masked_input
from src.inpainting_experiment import bounded_subset, make_loader


FEATURE_METHODS = ("global_mahalanobis", "local_knn_max", "local_knn_top5pct_mean")
DISCREPANCY_METHODS = ("discrepancy_mean", "discrepancy_max", "discrepancy_top5pct_mean")
STAGES = (1, 2)  # Zero-based indices for V2 stages 2 and 3.
GRID_STRIDE = 8
CONV_RADIUS = 21  # Stage 3 uses a 43x43 convolutional receptive field.


def visible_feature_cells(valid, hidden, pool_kernel):
    """Reject support touching hidden pixels, nonretina or image padding."""
    radius = CONV_RADIUS + GRID_STRIDE*(pool_kernel//2)
    blocked = F.pad((~valid | hidden).float(), (radius,)*4, value=1)
    overlap = F.max_pool2d(blocked, kernel_size=2*radius+1, stride=GRID_STRIDE)
    return overlap[:, 0] == 0


def encoder_view(model, images, hidden, pool_kernel, amp):
    with torch.amp.autocast(device_type=images.device.type, enabled=amp and images.is_cuda):
        stage_maps = extract_encoder_feature_maps(model, masked_input(images, hidden), STAGES)
    # Stride-4 stage 2 and stride-8 stage 3 have the same origin (pixel 0).
    # Subsample stage 2 at the exact stage-3 centers before V1 channel concatenation/pooling.
    aligned = {1: stage_maps[1][..., ::2, ::2].float(), 2: stage_maps[2].float()}
    return aligned, combine_local_feature_maps(aligned, STAGES, pool_kernel)


def view_inputs(batch, device, protocol):
    images, valid = batch["image"].to(device), batch["valid_mask"].to(device)
    hidden = batch["hidden_mask"].to(device) if protocol == "masked" else torch.zeros_like(valid)
    return images, valid, hidden


def masked_globals(stage3, cells):
    numerator = torch.where(cells[:, None], stage3, 0).sum(dim=(2, 3))
    return (numerator / cells.sum(dim=(1, 2)).clamp_min(1)[:, None]).cpu().numpy()


def _fit_references(model, reference, device, config, args, protocol, output):
    if reference.empty or not ((reference.split == "train") & (reference.level == 0)).all():
        raise ValueError("References require healthy training images only")
    loader = make_loader(reference, config, batch_size=args.batch_size)
    rng = np.random.default_rng(config["seed"])
    local, global_, counts = [], [], []
    for batch in tqdm(loader, desc=f"{protocol} healthy reference", unit="batch"):
        images, valid, hidden = view_inputs(batch, device, protocol)
        maps, embeddings = encoder_view(model, images, hidden, args.pool_kernel, args.amp)
        cells = visible_feature_cells(valid, hidden, args.pool_kernel)
        eligible = cells.flatten(1).any(1)
        counts.extend(cells.flatten(1).sum(1).cpu().tolist())
        if eligible.any():
            global_.append(masked_globals(maps[2][eligible], cells[eligible]))
            local.append(sample_masked_local_embeddings(
                embeddings[eligible], cells[eligible], patches_per_image=args.patches_per_reference_image,
                random_generator=rng,
            ))
    eligible = reference.assign(eligible_cells=counts)
    eligible.to_csv(output/f"reference_{protocol}_used.csv", index=False)
    eligible = eligible.loc[eligible.eligible_cells > 0]
    if len(eligible) < 2:
        raise ValueError(f"{protocol} needs at least two eligible healthy reference images")
    global_reference = fit_regularized_mahalanobis(np.concatenate(global_))
    local_reference = fit_local_memory_reference(
        np.concatenate(local), maximum_size=args.max_memory_bank_size, seed=config["seed"],
    )
    bank = local_reference.memory_bank
    if args.knn_k > len(bank):
        raise ValueError("k exceeds the fitted memory bank size")
    stats = {
        "healthy_reference_images_selected": len(reference), "healthy_reference_images_used": len(eligible),
        "healthy_reference_patients_used": eligible.patient_id.nunique(),
        "eligible_cells": describe(counts), "candidate_embeddings": local_reference.candidate_count,
        "bank_embeddings": len(bank), "bank_feature_dimension": bank.shape[1], "bank_bytes_float32": bank.nbytes,
        "distance_chunk_bytes_upper_bound": (
            min(args.memory_chunk_size, len(bank))*args.query_chunk_size*np.dtype(np.float32).itemsize
        ),
        "standardization": "healthy_train_only_per_channel", "bank_l2_normalized": local_reference.l2_normalized,
        "global_covariance_shrinkage": global_reference.shrinkage,
    }
    return global_reference, local_reference, stats


def _score_reference(maps, local, cells, references, bank, args):
    eligible = cells.flatten(1).any(1)
    global_reference, local_reference = references
    scores = {name: np.full(len(local), np.nan) for name in FEATURE_METHODS}
    score_map = torch.full_like(cells, torch.nan, dtype=torch.float32)
    if eligible.any():
        eligible_rows = eligible.cpu().numpy()
        scores["global_mahalanobis"][eligible_rows] = global_reference.score(
            masked_globals(maps[2][eligible], cells[eligible])
        )
        local_scores, eligible_map = score_local_feature_maps(
            local[eligible], cells[eligible], local_reference, bank, k=args.knn_k,
            query_chunk_size=args.query_chunk_size, memory_chunk_size=args.memory_chunk_size,
        )
        score_map[eligible] = eligible_map
        for name, value in local_scores.items():
            scores[name][eligible_rows] = value.cpu().numpy()
    return scores, score_map


def _score_discrepancy(model, original, images, valid, cells, config, args):
    prediction = reconstruct(model, images, valid, config, args, patterns=4)["reconstruction"]
    mosaic = torch.where(valid, prediction, images)
    _, recovered = encoder_view(model, mosaic, torch.zeros_like(valid), args.pool_kernel, args.amp)
    error_map = (original-recovered).abs().mean(1).masked_fill(~cells, torch.nan)
    scores = {name: np.full(len(images), np.nan) for name in DISCREPANCY_METHODS}
    for i in range(len(images)):
        values = error_map[i, cells[i]]
        if values.numel():
            count = max(1, math.ceil(.05*values.numel()))
            scores["discrepancy_mean"][i] = float(values.mean())
            scores["discrepancy_max"][i] = float(values.max())
            scores["discrepancy_top5pct_mean"][i] = float(values.topk(count).values.mean())
    return scores, error_map


def _save_example(output, protocol, row, images, hidden, maps, cells, score_map, index, args):
    original = images[index].permute(1, 2, 0).numpy()
    valid = cells[index].cpu().numpy()
    anomaly = score_map[index].cpu().numpy()
    activations = [np.where(valid, maps[stage][index].square().mean(0).sqrt().cpu().numpy(), np.nan)
                   for stage in STAGES]
    directory = output/"examples"/protocol
    title = "Feature discrepancy" if protocol == "discrepancy" else "Local feature kNN"
    vmax = args.discrepancy_vmax if protocol == "discrepancy" else args.feature_heatmap_vmax
    save_map_panels(directory/f"maps_{row['image']}.png", original, [
        ("Stage 2 RMS", activations[0], args.activation_vmax),
        ("Stage 3 RMS", activations[1], args.activation_vmax), (title, anomaly, vmax),
    ])
    np.savez_compressed(directory/f"maps_{row['image']}.npz", stage_2_rms=activations[0],
                        stage_3_rms=activations[1], anomaly=anomaly, eligible_cells=valid,
                        hidden_input=hidden[index, 0].cpu().numpy())
    if protocol != "discrepancy":
        save_feature_anomaly_example({**row, "original": original, "local_score_map": anomaly},
                                     directory, heatmap_vmax=vmax)


def _evaluate_features(model, used, device, config, args, output, protocol, references):
    loader = make_loader(used, config, batch_size=args.batch_size)
    bank = torch.from_numpy(references[1].memory_bank).to(device) if references else None
    base_eligible, queries, hidden_fractions = [], [], []
    rows, example_counts = [], {}
    compute_seconds = 0
    start = start_timer(device)
    for batch in tqdm(loader, desc=f"{protocol} validation", unit="batch"):
        images, valid, hidden = view_inputs(batch, device, protocol)
        compute_start = start_timer(device)
        maps, local = encoder_view(model, images, hidden, args.pool_kernel, args.amp)
        cells = visible_feature_cells(valid, hidden, args.pool_kernel)
        if protocol == "discrepancy":
            scores, score_map = _score_discrepancy(model, local, images, valid, cells, config, args)
        else:
            scores, score_map = _score_reference(maps, local, cells, references, bank, args)
        compute_seconds += elapsed_seconds(compute_start, device)
        counts = cells.flatten(1).sum(1).cpu().numpy()
        fractions = (hidden.flatten(1).sum(1)/valid.flatten(1).sum(1)).cpu().numpy()
        base_eligible.extend(counts)
        queries.extend(counts if bank is not None else np.zeros_like(counts))
        hidden_fractions.extend(fractions)
        for i in range(len(images)):
            row = metadata_row(batch, i)
            suffix = {f"{protocol}_{name}": values[i] for name, values in scores.items()}
            suffix.update({f"{protocol}_eligible_cells": counts[i],
                           f"{protocol}_hidden_fraction": fractions[i]})
            rows.append({**row, **suffix})
            level = row["level"]
            if counts[i] and example_counts.get(level, 0) < args.examples_per_level:
                example_counts[level] = example_counts.get(level, 0)+1
                _save_example(output, protocol, row, batch["image"], hidden, maps, cells, score_map, i, args)
    return pd.DataFrame(rows), {
        "validation_wall_seconds": elapsed_seconds(start, device),
        "validation_feature_and_scoring_seconds": compute_seconds,
        "validation_eligible_cells": describe(base_eligible),
        "validation_images_without_eligible_cells": int(np.count_nonzero(np.asarray(base_eligible) == 0)),
        "validation_hidden_fraction": describe(hidden_fractions),
        "validation_knn_queries": int(sum(queries)),
        "validation_knn_distances_evaluated": int(sum(queries))*len(bank) if bank is not None else 0,
    }


@torch.inference_mode()
def run_features(model, labels, used, device, config, args, output):
    protocols = ("full_rgb", "masked") if args.protocol == "both" else (args.protocol,)
    reference = bounded_subset(labels.loc[(labels.split == "train") & (labels.level == 0), METADATA],
                               args.reference_images, config["seed"])
    frame = used.copy()
    details = {}
    for protocol in protocols:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        stats, references = {}, None
        if protocol != "discrepancy":
            start = start_timer(device)
            global_reference, local_reference, stats = _fit_references(
                model, reference, device, config, args, protocol, output,
            )
            stats["reference_wall_seconds"] = elapsed_seconds(start, device)
            references = (global_reference, local_reference)
        scored, runtime = _evaluate_features(model, used, device, config, args, output, protocol, references)
        frame = frame.merge(scored, on=METADATA, how="left", validate="one_to_one")
        details[protocol] = {
            **stats, **runtime,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        }
    return frame, {
        "protocols": details, "encoder_stages_one_based": [2, 3], "feature_stride_px": GRID_STRIDE,
        "stage_conv_receptive_fields_px": [19, 43], "group_norm_couples_spatial_positions": True,
        "pooled_conv_support_px": 2*(CONV_RADIUS + GRID_STRIDE*(args.pool_kernel//2))+1,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
