"""Frozen WideResNet patch embeddings, shared V2 geometry, and healthy references."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from src.autoencoder_dataset import AutoencoderEyePACSDataset
from src.feature_anomaly import combine_local_feature_maps, fit_local_memory_reference, score_local_feature_maps
from src.frozen_v2_evaluation import METADATA
from src.frozen_v2_features import visible_feature_cells
from src.inpainting_dataset import retinal_field
from src.inpainting_experiment import sha256_file


IMAGENET_WEIGHTS = Wide_ResNet50_2_Weights.IMAGENET1K_V1
IMAGENET_SHA256 = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
IMAGE_SIZE = 512
STRIDES = (8, 16)
POOL_SIZE = 3
PATCHCORE_LAYER_DIMENSION = 512
SCORE_NAMES = ("local_knn_max", "local_knn_mean", "local_knn_top5pct_mean")
SHARED_SCORE_NAMES = ("local_knn_max", "local_knn_top5pct_mean")


class FrozenWideResNet(nn.Module):
    """Frozen ImageNet normalization, stem and layers 1–3. Input remains 512 px."""

    def __init__(self, backbone):
        super().__init__()
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2, self.layer3 = backbone.layer1, backbone.layer2, backbone.layer3
        transforms = IMAGENET_WEIGHTS.transforms()
        self.register_buffer("mean", torch.tensor(transforms.mean)[None, :, None, None])
        self.register_buffer("std", torch.tensor(transforms.std)[None, :, None, None])
        self.requires_grad_(False).eval()

    def forward(self, rgb):
        fine = self.layer2(self.layer1(self.stem((rgb-self.mean)/self.std)))
        return fine, self.layer3(fine)


def load_pretrained_encoder(path: Path, device):
    if not path.is_file():
        raise FileNotFoundError(f"Download the official WideResNet50-2 IMAGENET1K_V1 weights to {path}")
    if sha256_file(path) != IMAGENET_SHA256:
        raise ValueError("Weights do not match the official WideResNet50-2 IMAGENET1K_V1 SHA-256")
    backbone = wide_resnet50_2(weights=None)
    backbone.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return FrozenWideResNet(backbone).to(device)


def _check_role(frame, split):
    if split not in ("train", "val") or frame.empty or not frame.image.is_unique:
        raise ValueError("Expected nonempty unique images for a healthy training or validation role")
    if not frame.split.eq(split).all() or (split == "train" and not frame.level.eq(0).all()):
        raise ValueError("Reference data must be healthy train and evaluation data must be validation")


def verify_manifest(frame: pd.DataFrame, labels: pd.DataFrame, split: str):
    manifest = frame.loc[:, METADATA].reset_index(drop=True).copy()
    _check_role(manifest, split)
    canonical = labels.loc[labels.split.eq(split), METADATA].set_index("image")
    actual = manifest.set_index("image")
    if (not actual.index.isin(canonical.index).all()
            or not np.array_equal(actual.to_numpy(), canonical.loc[actual.index].to_numpy())):
        raise ValueError(f"Archived {split} image, patient or label differs from the canonical split")
    return manifest


class RetinalPatchDataset(AutoencoderEyePACSDataset):
    def __init__(self, frame, images_dir, split, mask_threshold):
        _check_role(frame, split)
        super().__init__(frame, images_dir, image_size=IMAGE_SIZE, preprocessing="crop_resize")
        self.mask_threshold = mask_threshold

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["valid_mask"] = retinal_field(item["image"], self.mask_threshold)
        return item


def align_centers(features, target_shape, source_stride, target_stride, *, mode="bilinear"):
    """Resample grids whose first receptive-field center is input pixel (0, 0)."""
    if features.shape[-2:] == target_shape and source_stride == target_stride:
        return features
    source_h, source_w = features.shape[-2:]
    axes = [
        torch.arange(size, device=features.device, dtype=features.dtype)*(2*target_stride/(source_stride*max(1, source-1)))-1
        for size, source in zip(target_shape, (source_h, source_w))
    ]
    yy, xx = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None].expand(features.shape[0], -1, -1, -1)
    return F.grid_sample(features, grid, mode=mode, padding_mode="border", align_corners=True)


def patch_descriptors(features, dimension=PATCHCORE_LAYER_DIMENSION):
    """Compress explicit native 3×3 neighborhoods before spatial alignment."""
    b, _, h, w = features.shape
    patches = F.unfold(features, kernel_size=POOL_SIZE, padding=POOL_SIZE//2)
    # Each spatial location is a batch item so adaptive pooling uses the feature axis.
    patches = patches.transpose(1, 2).reshape(b*h*w, 1, -1)
    compressed = F.adaptive_avg_pool1d(patches, dimension)
    return compressed.reshape(b, h, w, dimension).permute(0, 3, 1, 2)


def local_embeddings(fine, coarse, protocol):
    fine, coarse = fine.float(), coarse.float()
    if protocol == "matched":
        aligned = align_centers(coarse, fine.shape[-2:], *reversed(STRIDES))
        return combine_local_feature_maps({2: fine, 3: aligned}, (2, 3), pool_kernel=POOL_SIZE)
    if protocol == "patchcore":
        fine, coarse = patch_descriptors(fine), patch_descriptors(coarse)
        aligned = align_centers(coarse, fine.shape[-2:], *reversed(STRIDES))
        return torch.cat((fine, aligned), dim=1)
    raise ValueError(f"Unknown feature protocol: {protocol}")


def eligible_patch_cells(fov):
    """Match the V2 Full RGB scoring geometry and sampling grid."""
    return visible_feature_cells(fov, torch.zeros_like(fov), POOL_SIZE)


@torch.inference_mode()
def coreset_indices(features, size, seed, device, projection_dim=128):
    """Farthest-first in a reproducible projection using one distance per candidate."""
    if size <= 0 or projection_dim <= 0:
        raise ValueError("Coreset size and projection dimensions must be positive")
    if size >= len(features):
        return np.arange(len(features))
    rng = np.random.default_rng(seed)
    projected = torch.as_tensor(features, dtype=torch.float32, device=device)
    if projected.shape[1] > projection_dim:
        transform = rng.standard_normal((projected.shape[1], projection_dim), dtype=np.float32)
        projected = projected @ torch.from_numpy(transform).to(device) / np.sqrt(projection_dim)
    closest = torch.full((len(features),), torch.inf, device=device)
    selected = torch.empty(size, dtype=torch.long, device=device)
    index = torch.tensor([rng.integers(len(features))], dtype=torch.long, device=device)
    for step in range(size):
        selected[step:step+1] = index
        distance = (projected-projected.index_select(0, index)).square().sum(dim=1)
        closest = torch.minimum(closest, distance)
        closest.index_fill_(0, index, -1)
        index = closest.argmax().view(1)
    return selected.cpu().numpy()


def fit_bank(candidates, size, seed, selection, device):
    if selection == "random":
        return fit_local_memory_reference(candidates, maximum_size=size, seed=seed)
    if selection == "coreset":
        reference = fit_local_memory_reference(candidates, maximum_size=len(candidates), seed=seed)
        selected = coreset_indices(reference.memory_bank, size, seed, device)
        return replace(reference, memory_bank=np.ascontiguousarray(reference.memory_bank[selected]))
    raise ValueError(f"Unknown bank selection: {selection}")


def score_patches(embeddings, cells, reference, bank, query_chunk, memory_chunk):
    scores, distance_map = score_local_feature_maps(
        embeddings, cells, reference, bank, k=1, query_chunk_size=query_chunk, memory_chunk_size=memory_chunk,
    )
    means = torch.where(cells, distance_map, 0).sum(dim=(1, 2))/cells.sum(dim=(1, 2))
    return {**scores, "local_knn_mean": means}, distance_map


def pixel_heatmap(distance_map, fov):
    """Masked bilinear interpolation back to pixel coordinates, without filling invalid regions."""
    valid = distance_map.isfinite()[None, None]
    target = fov.shape[-2:]
    clean = distance_map.nan_to_num(0)[None, None]
    weights = align_centers(valid.float(), target, STRIDES[0], 1)[0, 0]
    near = align_centers(valid.float(), target, STRIDES[0], 1, mode="nearest")[0, 0] > .5
    values = align_centers(clean, target, STRIDES[0], 1)[0, 0]/weights.clamp_min(1e-8)
    return values.masked_fill(~(near & fov), torch.nan)
