"""Masked-only loss, coverage-aware inference and fixed-direction scores."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.inpainting_dataset import masked_input


MASK_SCHEDULES = ("original", "stride-aligned")
STRIDE_ALIGNED_OFFSETS = ((0, 0), (8, 8), (16, 16), (24, 24))


def region_l1(predictions: torch.Tensor, targets: torch.Tensor,
              region: torch.Tensor) -> torch.Tensor:
    if predictions.shape != targets.shape or region.shape != (targets.shape[0], 1, *targets.shape[-2:]):
        raise ValueError("Prediction/target/region dimensions do not match")
    count = region.flatten(1).sum(1)
    if (count == 0).any():
        raise ValueError("Cannot measure reconstruction loss in an empty region")
    error = (predictions.float() - targets.float()).abs().mean(1, keepdim=True)
    return (error * region).flatten(1).sum(1) / count


def inpainting_loss(predictions: torch.Tensor, targets: torch.Tensor,
                    hidden: torch.Tensor, valid: torch.Tensor,
                    visible_weight: float = 0.0) -> torch.Tensor:
    """Optional visible contribution is capped at 10% of the hidden loss.

    The detached coefficient avoids optimizing through the balancing rule.
    """
    if not 0 <= visible_weight <= 0.1:
        raise ValueError("visible_weight must be in [0,0.1]")
    if (hidden.bool() & ~valid.bool()).any():
        raise ValueError("Hidden regions must lie inside the retinal FOV")
    loss = region_l1(predictions, targets, hidden).mean()
    if visible_weight:
        visible = region_l1(predictions, targets, valid & ~hidden).mean()
        balance = (loss.detach() / visible.detach().clamp_min(1e-12)).clamp(max=1)
        loss = loss + visible_weight * balance * visible
    return loss


def inference_masks(valid: torch.Tensor, patch_size: int = 32,
                    patterns: int = 4, groups: int = 4, seed: int = 42, *,
                    mask_schedule: str = "original"):
    """Yield Bx1xHxW masks; every group-cycle measures the entire retinal field.

    Random balanced assignment hides approximately 1/groups of grid cells at
    once. Subsequent cycles shift the grid and randomize assignments. Supports
    partial cycles explicitly, whose uncovered pixels must remain unmeasured.
    Stride-aligned inference opts into four fixed cycles on the 32-pixel grid.
    """
    if valid.ndim != 4 or valid.shape[1] != 1 or not valid.flatten(1).any(1).all():
        raise ValueError("Expected nonempty Bx1xHxW retinal fields")
    if patch_size <= 0 or patterns <= 0 or groups < 2:
        raise ValueError("Positive patch_size/patterns and groups >=2 required")
    h, w = valid.shape[-2:]
    if mask_schedule not in MASK_SCHEDULES:
        raise ValueError(f"Unknown mask schedule: {mask_schedule}")
    if mask_schedule == "stride-aligned" and (
        (patch_size, patterns, groups) != (32, 16, 4) or h % patch_size or w % patch_size
    ):
        raise ValueError("Stride-aligned inference requires 16 patterns, four groups, and a tiled 32-pixel grid")
    rng = torch.Generator().manual_seed(seed)
    for cycle in range(math.ceil(patterns/groups)):
        offset_y = 0 if cycle == 0 else int(torch.randint(patch_size, (), generator=rng))
        offset_x = 0 if cycle == 0 else int(torch.randint(patch_size, (), generator=rng))
        if mask_schedule == "stride-aligned":
            # Keep the legacy RNG draws. At 512 with seed 42 both protocols
            # have the same grid dimensions per cycle and thus identical tile labels.
            offset_y, offset_x = STRIDE_ALIGNED_OFFSETS[cycle]
        ys = (torch.arange(h) + offset_y) // patch_size
        xs = (torch.arange(w) + offset_x) // patch_size
        nx, ny = int(xs.max())+1, int(ys.max())+1
        assignment = torch.empty(ny*nx, dtype=torch.long)
        assignment[torch.randperm(ny*nx, generator=rng)] = torch.arange(ny*nx) % groups
        grid = assignment[(ys[:, None]*nx + xs[None, :])].to(valid.device)
        for group in range(min(groups, patterns-cycle*groups)):
            yield (grid == group)[None, None] & valid.bool()


def aggregate_scores(anomaly_map: torch.Tensor, coverage: torch.Tensor,
                     valid: torch.Tensor, patch_size: int = 32,
                     top_k: int = 5, min_patch_fraction: float = 0.5, *,
                     allow_empty_region: bool = False) -> dict[str, torch.Tensor]:
    """Score measured retinal pixels; optional empty-region NaNs support FOV ablations."""
    if anomaly_map.shape != coverage.shape or anomaly_map.shape != valid.shape:
        raise ValueError("Map, coverage and FOV shapes must match")
    if top_k <= 0 or patch_size <= 0 or not 0 < min_patch_fraction <= 1:
        raise ValueError("Invalid patch scoring settings")
    measured = valid.bool() & (coverage > 0)
    scores = {name: [] for name in ("mean", "top5pct", "patch_max", "patch_topk")}
    for values, mask in zip(anomaly_map, measured):
        pixels = values[mask]
        if not pixels.numel() and allow_empty_region:
            for method_scores in scores.values():
                method_scores.append(values.new_tensor(torch.nan))
            continue
        if not pixels.numel() or not torch.isfinite(pixels).all():
            raise ValueError("No finite measured retinal errors")
        scores["mean"].append(pixels.mean())
        scores["top5pct"].append(pixels.topk(max(1, math.ceil(.05*pixels.numel()))).values.mean())
        # Ceil pooling includes edge cells; count uses the full patch area.
        clean = torch.where(mask, values, 0).unsqueeze(0)
        count = F.avg_pool2d(mask.float().unsqueeze(0), patch_size, patch_size,
                             ceil_mode=True, count_include_pad=True, divisor_override=1)
        sums = F.avg_pool2d(clean, patch_size, patch_size, ceil_mode=True,
                           count_include_pad=True, divisor_override=1)
        patch_means = (sums / count.clamp_min(1))[count >= patch_size**2*min_patch_fraction]
        if not patch_means.numel():
            if allow_empty_region:
                scores["patch_max"].append(values.new_tensor(torch.nan))
                scores["patch_topk"].append(values.new_tensor(torch.nan))
                continue
            raise ValueError("No adequately measured patches; check FOV/coverage/patch_size")
        scores["patch_max"].append(patch_means.max())
        scores["patch_topk"].append(patch_means.topk(min(top_k, patch_means.numel())).values.mean())
    return {name: torch.stack(values) for name, values in scores.items()}


@torch.inference_mode()
def masked_reconstruction(model: nn.Module, images: torch.Tensor, valid: torch.Tensor,
                          *, patch_size: int = 32, patterns: int = 4,
                          pattern_batch_size: int = 2, groups: int = 4,
                          seed: int = 42, use_amp: bool = False,
                          require_full_coverage: bool = True,
                          score_patch_size: int = 32, top_k: int = 5,
                          mask_schedule: str = "original") -> dict:
    """Batch image/pattern pairs, accumulate predictions ONLY where hidden.

    pattern_batch_size multiplies image batch size. Model mode is restored.
    NaN explicitly marks unmeasured pixels in both residual and reconstruction.
    """
    if pattern_batch_size <= 0:
        raise ValueError("pattern_batch_size must be positive")
    if images.ndim != 4 or images.shape[1] != 3 or valid.shape != (images.shape[0], 1, *images.shape[-2:]):
        raise ValueError("Expected matching RGB images and one-channel FOV")
    coverage = torch.zeros_like(valid, dtype=torch.float32)
    residual_sum = torch.zeros_like(coverage)
    reconstruction_sum = torch.zeros_like(images, dtype=torch.float32)
    masks = inference_masks(valid, patch_size, patterns, groups, seed, mask_schedule=mask_schedule)
    pending = []
    first_input = first_prediction = first_hidden = None
    was_training = model.training
    model.eval()
    try:
        for index, hidden in enumerate(masks):
            pending.append(hidden)
            if len(pending) < pattern_batch_size and index+1 < patterns:
                continue
            stacked = torch.cat(pending)
            repeated = images.repeat(len(pending), 1, 1, 1)
            inputs = masked_input(repeated, stacked)
            with torch.amp.autocast(device_type=images.device.type,
                                    enabled=use_amp and images.device.type == "cuda"):
                predictions = model(inputs).float()
            if predictions.shape != repeated.shape or not torch.isfinite(predictions).all():
                raise ValueError("Model must return finite RGB predictions matching the images")
            if first_input is None:
                b = images.shape[0]
                first_input = inputs[:b, :3].clone()
                first_prediction = predictions[:b].clone()
                first_hidden = stacked[:b].clone()
            for prediction, mask in zip(predictions.split(len(images)), pending):
                residual_sum += (prediction-images).abs().mean(1, keepdim=True) * mask
                reconstruction_sum += prediction * mask
                coverage += mask
            pending.clear()
    finally:
        model.train(was_training)
    measured = valid.bool() & (coverage > 0)
    if require_full_coverage and (valid.bool() & ~measured).any():
        raise ValueError("Incomplete retinal coverage: increase patterns to a full group-cycle")
    residual = (residual_sum / coverage.clamp_min(1)).masked_fill(~measured, torch.nan)
    reconstruction = (reconstruction_sum / coverage.clamp_min(1)).masked_fill(~measured.expand_as(images), torch.nan)
    return {"anomaly_map": residual, "coverage": coverage, "reconstruction": reconstruction,
            "first_input": first_input, "first_prediction": first_prediction,
            "first_hidden": first_hidden,
            "coverage_fraction": measured.flatten(1).sum(1)/valid.flatten(1).sum(1),
            "scores": aggregate_scores(residual, coverage, valid, score_patch_size, top_k)}
