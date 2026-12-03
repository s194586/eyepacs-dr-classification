"""Healthy-only inpainting data and stateless, worker-independent patch masks."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from src.anomaly_detection import create_retinal_mask
from src.autoencoder_dataset import AutoencoderEyePACSDataset


def retinal_field(image: torch.Tensor, threshold: float = 0.02) -> torch.Tensor:
    """Largest connected foreground, with holes filled, as geometric FOV.

    Filling holes prevents dark vessels/lesions from being excluded by a local
    intensity threshold. This is an approximate FOV, not a lesion annotation.
    Runs on CPU before masking; only geometry is retained.
    """
    foreground = create_retinal_mask(image.unsqueeze(0), threshold)[0, 0].cpu().numpy()
    labels, count = ndimage.label(foreground)
    if count == 0:
        raise ValueError("Empty retinal field: check image quality/preprocessing")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    field = ndimage.binary_fill_holes(labels == sizes.argmax())
    return torch.from_numpy(field.copy()).unsqueeze(0).bool()


def sample_seed(seed: int, image_name: str, epoch: int = 0) -> int:
    payload = f"{seed}:{epoch}:{image_name}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2**63-1)


def random_patch_mask(
    valid: torch.Tensor, patch_size: int, fraction: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Select random nonempty cells until the requested retinal area is hidden.

    Fraction is approximate (one patch of rounding). Every selected pixel lies
    inside the FOV, and every nonempty boundary cell is eligible.
    """
    if valid.ndim != 3 or valid.shape[0] != 1:
        raise ValueError("valid must have shape 1xHxW")
    h, w = valid.shape[-2:]
    if patch_size <= 0 or h % patch_size or w % patch_size:
        raise ValueError("patch_size must divide image dimensions")
    if not 0 < fraction < 1:
        raise ValueError("mask fraction must be strictly between 0 and 1")
    counts = F.avg_pool2d(valid.float(), patch_size, patch_size).flatten()
    eligible = torch.where(counts > 0)[0]
    if eligible.numel() < 2:
        raise ValueError("Need at least two nonempty retinal patches")
    order = eligible[torch.randperm(len(eligible), generator=generator)]
    cumulative = counts[order].cumsum(0)
    target = counts.sum() * fraction
    n = min(int(torch.searchsorted(cumulative, target)) + 1, len(order)-1)
    cells = torch.zeros_like(counts, dtype=torch.bool)
    cells[order[:n]] = True
    hidden = cells.reshape(1, h//patch_size, w//patch_size)
    return hidden.repeat_interleave(patch_size, -2).repeat_interleave(patch_size, -1) & valid.bool()


def masked_input(images: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    """Replace hidden RGB with a constant BEFORE any learned transformation.

    No image-derived fill values, features or unmasked shortcut are supplied.
    The fourth channel is 1 for hidden pixels and 0 for visible pixels.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must have shape Bx3xHxW")
    if hidden.shape != (images.shape[0], 1, *images.shape[-2:]):
        raise ValueError("hidden must have shape Bx1xHxW matching images")
    hidden = hidden.bool()
    rgb = images.masked_fill(hidden.expand_as(images), 0.0)
    return torch.cat((rgb, hidden.to(images.dtype)), dim=1)


class InpaintingEyePACSDataset(AutoencoderEyePACSDataset):
    """Masks depend on seed, image ID and epoch, never worker RNG or order.

    Use nonpersistent workers so set_epoch propagates at each iterator creation.
    Validation always uses epoch=0, including after resumption.
    """

    def __init__(self, *args, training: bool = False, seed: int = 42,
                 patch_size: int = 32, mask_fraction: float = 0.25,
                 mask_threshold: float = 0.02, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if "split" not in self.labels_df:
            raise ValueError("Explicit patient-separated train/val splits are required")
        if training and not ((self.labels_df["level"] == 0) &
                             (self.labels_df["split"] == "train")).all():
            raise ValueError("Gradient updates require level-0 training images only")
        if not self.labels_df["split"].isin(["train", "val"]).all():
            raise ValueError("V2 datasets accept train/val only; test access is disabled")
        if patch_size not in (16, 32) or self.image_size % patch_size:
            raise ValueError("Use patch_size 16 or 32 dividing image_size")
        if not 0 < mask_fraction < 1:
            raise ValueError("mask_fraction must be in (0,1)")
        self.training, self.seed = training, seed
        self.patch_size, self.mask_fraction = patch_size, mask_fraction
        self.mask_threshold, self.epoch = mask_threshold, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch if self.training else 0

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        valid = retinal_field(item["image"], self.mask_threshold)
        generator = torch.Generator().manual_seed(sample_seed(
            self.seed, item["image_name"], self.epoch))
        hidden = random_patch_mask(valid, self.patch_size, self.mask_fraction, generator)
        item.update(valid_mask=valid, hidden_mask=hidden,
                    input=masked_input(item["image"][None], hidden[None])[0])
        return item
