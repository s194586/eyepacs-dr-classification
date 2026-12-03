"""Localized reconstruction-residual scores for frozen autoencoders."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class ScoreMethod:
    name: str
    description: str


SCORE_METHODS = (
    ScoreMethod("global_mean_l1", "Masked mean pixel residual"),
    ScoreMethod("top_1pct_pixel_l1", "Mean of highest 1% valid pixel residuals"),
    ScoreMethod("top_5pct_pixel_l1", "Mean of highest 5% valid pixel residuals"),
    ScoreMethod("patch16_max", "Maximum valid 16x16 patch mean residual"),
    ScoreMethod(
        "patch16_top3_mean",
        "Mean of three highest valid 16x16 patch mean residuals",
    ),
    ScoreMethod("patch32_max", "Maximum valid 32x32 patch mean residual"),
    ScoreMethod(
        "patch32_top3_mean",
        "Mean of three highest valid 32x32 patch mean residuals",
    ),
)
SCORE_COLUMNS = tuple(method.name for method in SCORE_METHODS)


def calculate_pixel_residuals(
    originals: torch.Tensor,
    reconstructions: torch.Tensor,
) -> torch.Tensor:
    """Return float32 per-pixel mean-channel absolute residuals (BHW)."""
    if originals.shape != reconstructions.shape or originals.ndim != 4:
        raise ValueError(
            "Originals and reconstructions must be equal-shaped BCHW tensors"
        )
    return torch.abs(originals.float() - reconstructions.float()).mean(dim=1)


def _validate_residual_and_mask(
    residuals: torch.Tensor,
    masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if residuals.ndim != 3:
        raise ValueError("Residuals must have BHW shape")
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.shape != residuals.shape:
        raise ValueError("Masks must have BHW or B1HW shape matching residuals")
    return residuals.float(), masks.bool()


def masked_global_mean_scores(
    residuals: torch.Tensor,
    masks: torch.Tensor,
) -> torch.Tensor:
    residuals, masks = _validate_residual_and_mask(residuals, masks)
    valid_counts = masks.sum(dim=(1, 2))
    totals = (residuals * masks).sum(dim=(1, 2))
    scores = totals / valid_counts.clamp_min(1)
    return scores.masked_fill(valid_counts == 0, torch.nan)


def masked_top_fraction_scores(
    residuals: torch.Tensor,
    masks: torch.Tensor,
    fraction: float,
) -> torch.Tensor:
    """Mean the largest ceil(fraction * valid_pixels) residuals per image."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    residuals, masks = _validate_residual_and_mask(residuals, masks)
    batch_scores = []
    for residual, mask in zip(residuals, masks):
        valid_residuals = residual[mask]
        if valid_residuals.numel() == 0:
            batch_scores.append(residual.new_tensor(float("nan")))
            continue
        selected_count = max(
            1,
            int(torch.ceil(
                residual.new_tensor(valid_residuals.numel() * fraction)
            ).item()),
        )
        top_values = torch.topk(
            valid_residuals,
            k=selected_count,
            largest=True,
            sorted=False,
        ).values
        batch_scores.append(top_values.mean())
    return torch.stack(batch_scores)


def patch_residual_scores(
    residuals: torch.Tensor,
    masks: torch.Tensor,
    patch_size: int,
    min_mask_coverage: float = 0.25,
    top_k: int = 3,
) -> dict[str, torch.Tensor]:
    """Aggregate masked residuals in non-overlapping spatial patches.

    Patches covering less than ``min_mask_coverage`` of their full area are
    invalid. ``top_k_mean`` is NaN when fewer than ``top_k`` patches are valid.
    The returned patch map uses NaN for invalid patches.
    """
    if patch_size <= 0 or top_k <= 0:
        raise ValueError("patch_size and top_k must be positive")
    if not 0.0 <= min_mask_coverage <= 1.0:
        raise ValueError("min_mask_coverage must be between 0 and 1")

    residuals, masks = _validate_residual_and_mask(residuals, masks)
    batch_size, height, width = residuals.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Image size {height}x{width} is not divisible by patch size {patch_size}"
        )

    residual_patches = F.unfold(
        residuals.unsqueeze(1),
        kernel_size=patch_size,
        stride=patch_size,
    )
    mask_patches = F.unfold(
        masks.float().unsqueeze(1),
        kernel_size=patch_size,
        stride=patch_size,
    )
    valid_pixel_counts = mask_patches.sum(dim=1)
    coverage = valid_pixel_counts / float(patch_size * patch_size)
    valid_patches = coverage >= min_mask_coverage
    patch_means = (
        (residual_patches * mask_patches).sum(dim=1)
        / valid_pixel_counts.clamp_min(1.0)
    )
    patch_means = patch_means.masked_fill(~valid_patches, torch.nan)

    valid_counts = valid_patches.sum(dim=1)
    negative_infinity = torch.full_like(patch_means, -torch.inf)
    sortable = torch.where(valid_patches, patch_means, negative_infinity)
    maximum = sortable.max(dim=1).values
    maximum = maximum.masked_fill(valid_counts == 0, torch.nan)

    selected = torch.topk(
        sortable,
        k=min(top_k, sortable.shape[1]),
        dim=1,
        largest=True,
        sorted=False,
    ).values
    top_k_mean = selected[:, :top_k].mean(dim=1)
    top_k_mean = top_k_mean.masked_fill(valid_counts < top_k, torch.nan)

    grid_height = height // patch_size
    grid_width = width // patch_size
    return {
        "maximum": maximum,
        "top_k_mean": top_k_mean,
        "patch_map": patch_means.reshape(batch_size, grid_height, grid_width),
        "mask_coverage": coverage.reshape(batch_size, grid_height, grid_width),
    }


def calculate_all_anomaly_scores(
    residuals: torch.Tensor,
    masks: torch.Tensor,
    min_patch_mask_coverage: float = 0.25,
) -> tuple[dict[str, torch.Tensor], dict[int, torch.Tensor]]:
    """Compute every controlled score from one batch of residual maps."""
    patch16 = patch_residual_scores(
        residuals,
        masks,
        patch_size=16,
        min_mask_coverage=min_patch_mask_coverage,
    )
    patch32 = patch_residual_scores(
        residuals,
        masks,
        patch_size=32,
        min_mask_coverage=min_patch_mask_coverage,
    )
    scores = {
        "global_mean_l1": masked_global_mean_scores(residuals, masks),
        "top_1pct_pixel_l1": masked_top_fraction_scores(residuals, masks, 0.01),
        "top_5pct_pixel_l1": masked_top_fraction_scores(residuals, masks, 0.05),
        "patch16_max": patch16["maximum"],
        "patch16_top3_mean": patch16["top_k_mean"],
        "patch32_max": patch32["maximum"],
        "patch32_top3_mean": patch32["top_k_mean"],
    }
    patch_maps = {16: patch16["patch_map"], 32: patch32["patch_map"]}
    return scores, patch_maps


def validate_per_image_score_table(
    score_table: pd.DataFrame,
    expected_images: list[str] | tuple[str, ...],
) -> None:
    """Verify all methods cover the exact intended image list once."""
    required = {"image", *SCORE_COLUMNS}
    missing = required.difference(score_table.columns)
    if missing:
        raise ValueError(f"Per-image score table is missing: {sorted(missing)}")
    actual_images = score_table["image"].astype(str).tolist()
    if actual_images != [str(image) for image in expected_images]:
        raise ValueError("Scored image list or order differs from validation input")
    if score_table["image"].duplicated().any():
        raise ValueError("Per-image score table contains duplicate images")
    if score_table[list(SCORE_COLUMNS)].isna().any().any():
        raise ValueError("At least one scoring method produced an invalid score")
