"""Fixed pixel and local feature discrepancies for the frozen RGB V3 model."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from math import ceil

import numpy as np
import torch
from torch.nn import functional as F

from src.anomaly_scoring import calculate_pixel_residuals, masked_top_fraction_scores
from src.retinal_restoration_evaluation import PRIMARY_SCORE, reconstruct


PIXEL_SCORES = (
    PRIMARY_SCORE, "green_l1", "illum_rgb", "illum_green", "highpass_rgb", "highpass_green",
)
# Post-ReLU block outputs, indexed as in the V3 model, with their input-pixel strides.
FEATURE_LAYERS = {"enc2": (1, 2), "enc3": (2, 4), "enc4": (3, 8), "bottleneck": (4, 16)}
DISTANCES = ("euclidean", "cosine")
SCORES = (*PIXEL_SCORES, *(f"{layer}_{distance}" for layer in FEATURE_LAYERS for distance in DISTANCES))
TOP_FRACTION = 0.01
MIN_CELL_FOV = 0.5
STD_FLOOR = 0.05
COSINE_EPS = 1e-8
ILLUM_STRIDE = 4
ILLUM_SIGMA = 24.0
LOG_OFFSET = 0.05
HIGHPASS_SIGMA = 3.0
GAUSSIAN_TRUNCATION = 3
BLUR_EPS = 1e-6


def scoring_spec():
    return {
        "scores": SCORES,
        "top_fraction": TOP_FRACTION,
        "feature_layers": FEATURE_LAYERS,
        "min_feature_cell_fov": MIN_CELL_FOV,
        "feature_channel_std_floor": STD_FLOOR,
        "cosine_eps": COSINE_EPS,
        "illum_sigma_pixels": ILLUM_SIGMA,
        "illum_decimation": ILLUM_STRIDE,
        "illum_log_offset": LOG_OFFSET,
        "highpass_sigma_pixels": HIGHPASS_SIGMA,
        "gaussian_truncation_sigma": GAUSSIAN_TRUNCATION,
        "masked_blur_eps": BLUR_EPS,
    }


def _record(features, name, _module, _inputs, output):
    features[name] = output


def reconstruct_with_features(model, batch, device, amp):
    """Run the original RGB forward and capture the same encoder pass at four stages."""
    features = {}
    with ExitStack() as stack:
        for name, (index, _) in FEATURE_LAYERS.items():
            handle = model.encoder[index].register_forward_hook(partial(_record, features, name))
            stack.callback(handle.remove)
        observed, restored = reconstruct(model, batch, device, amp)
    if restored.shape != observed.shape or restored.shape[1] != 3:
        raise ValueError("Frozen V3 must return same-size RGB")
    return observed, restored, features


def encode(model, rgb, amp):
    """Apply V3's encoder and pooling to RGB, including decoded RGB."""
    features = {}
    layers = {index: name for name, (index, _) in FEATURE_LAYERS.items()}
    with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16, enabled=amp):
        x = rgb
        for index, block in enumerate(model.encoder):
            x = block(F.max_pool2d(x, 2) if index else x)
            if index in layers:
                features[layers[index]] = x
    return features


def feature_fields(field):
    return {name: F.avg_pool2d(field[:, None].float(), stride)[:, 0].ge(MIN_CELL_FOV)
            for name, (_, stride) in FEATURE_LAYERS.items()}


@torch.inference_mode()
def fit_normalizer(model, loader, device, amp):
    """Streaming per-channel moments over original RGB of DR0 training eyes."""
    totals = {}
    for batch in loader:
        if any(split != "train" for split in batch["split"]) or batch["level"].ne(0).any():
            raise ValueError("Feature normalization requires DR0 training eyes")
        observed = batch["observed"].to(device, non_blocking=True)
        fields = feature_fields(batch["field"].to(device, non_blocking=True))
        for name, values in encode(model, observed, amp).items():
            mask = fields[name][:, None]
            masked = values.float() * mask
            dims = (0, 2, 3)
            count = int(mask.sum().item())
            sums = masked.sum(dims).cpu().numpy().astype(np.float64)
            squares = masked.square().sum(dims).cpu().numpy().astype(np.float64)
            if name in totals:
                previous_count, previous_sums, previous_squares = totals[name]
                count, sums, squares = count + previous_count, sums + previous_sums, squares + previous_squares
            totals[name] = count, sums, squares
    stats = {}
    for name in FEATURE_LAYERS:
        count, sums, squares = totals[name]
        if count == 0:
            raise ValueError(f"No valid training cells for {name}")
        mean = sums / count
        std = np.sqrt(np.maximum(squares / count - mean**2, 0))
        stats[name] = {"training_cells": count, "mean": mean.tolist(), "std": std.tolist(),
                       "std_used": np.maximum(std, STD_FLOOR).tolist()}
    return stats


def normalizer_tensors(stats, device):
    return {name: tuple(torch.tensor(stats[name][key], device=device, dtype=torch.float32)[None, :, None, None]
                        for key in ("mean", "std_used")) for name in FEATURE_LAYERS}


def _gaussian_blur(values, sigma):
    radius = ceil(GAUSSIAN_TRUNCATION * sigma)
    coordinates = torch.arange(-radius, radius + 1, device=values.device, dtype=values.dtype)
    weights = (-0.5 * (coordinates / sigma).square()).exp()
    kernel = (weights / weights.sum()).view(1, 1, 1, -1).repeat(values.shape[1], 1, 1, 1)
    blurred = F.conv2d(values, kernel, padding=(0, radius), groups=values.shape[1])
    return F.conv2d(blurred, kernel.transpose(-1, -2), padding=(radius, 0), groups=values.shape[1])


def _local_background(values, field, sigma, stride=1):
    weights = field[:, None].float()
    channels = torch.cat((weights, values * weights), dim=1)
    if stride > 1:
        channels = F.avg_pool2d(channels, stride)
    channels = _gaussian_blur(channels, sigma / stride)
    if stride > 1:
        channels = F.interpolate(channels, size=values.shape[-2:], mode="bilinear", align_corners=False)
    return channels[:, 1:] / channels[:, :1].clamp_min(BLUR_EPS)


def pixel_maps(observed, restored, field):
    """Apply each filter after RGB decoding, with FOV-normalized smoothing."""
    observed, restored = observed.float(), restored.float()
    signed = observed - restored
    background = _local_background(torch.cat((observed, restored), dim=1), field, ILLUM_SIGMA, ILLUM_STRIDE)
    first, second = background.chunk(2, dim=1)
    # Difference between the two log local-contrast images.
    illum = ((observed + LOG_OFFSET).log() - (first + LOG_OFFSET).log()
             - (restored + LOG_OFFSET).log() + (second + LOG_OFFSET).log()).abs()
    highpass = (signed - _local_background(signed, field, HIGHPASS_SIGMA)).abs()
    return {
        PRIMARY_SCORE: calculate_pixel_residuals(observed, restored),
        "green_l1": signed[:, 1].abs(),
        "illum_rgb": illum.mean(dim=1), "illum_green": illum[:, 1],
        "highpass_rgb": highpass.mean(dim=1), "highpass_green": highpass[:, 1],
    }


def feature_maps(observed, restored, normalizer):
    """Compare corresponding locations after a shared, train-only channel transform."""
    maps = {}
    for name in FEATURE_LAYERS:
        mean, std = normalizer[name]
        first = (observed[name].float() - mean) / std
        second = (restored[name].float() - mean) / std
        maps[f"{name}_euclidean"] = (first - second).square().mean(dim=1).sqrt()
        similarity = F.cosine_similarity(first, second, dim=1, eps=COSINE_EPS).clamp(-1, 1)
        both_zero = (first.norm(dim=1) <= COSINE_EPS) & (second.norm(dim=1) <= COSINE_EPS)
        maps[f"{name}_cosine"] = (1 - similarity).masked_fill(both_zero, 0)
    return maps


def map_fields(field):
    valid_features = feature_fields(field)
    return {**dict.fromkeys(PIXEL_SCORES, field),
            **{f"{name}_{distance}": valid for name, valid in valid_features.items() for distance in DISTANCES}}


def _batched_top_one_percent(values, valid):
    counts = valid.flatten(1).sum(dim=1)
    selected = (counts + 99) // 100
    capacity = (values.shape[-2] * values.shape[-1] + 99) // 100
    largest = values.masked_fill(~valid, -torch.inf).flatten(1).topk(capacity).values
    keep = torch.arange(capacity, device=values.device)[None] < selected[:, None]
    return largest.masked_fill(~keep, 0).sum(dim=1) / selected.clamp_min(1)


def image_scores(maps, fields):
    return {name: (masked_top_fraction_scores(values, fields[name], TOP_FRACTION).nan_to_num(nan=0)
                   if name == PRIMARY_SCORE else _batched_top_one_percent(values, fields[name]))
            for name, values in maps.items()}


def discrepancy_maps(observed, restored, encoded_observed, encoded_restored, field, normalizer):
    return {**pixel_maps(observed, restored, field),
            **feature_maps(encoded_observed, encoded_restored, normalizer)}


def score_batch(model, batch, device, amp, normalizer):
    observed, restored, encoded_observed = reconstruct_with_features(model, batch, device, amp)
    encoded_restored = encode(model, restored, amp)
    field = batch["field"].to(device, non_blocking=True)
    return restored, discrepancy_maps(observed, restored, encoded_observed, encoded_restored, field, normalizer)
