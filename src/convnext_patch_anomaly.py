"""Native ConvNeXt-Large features and nested healthy reference sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Large_Weights, convnext_large

from src.autoencoder_dataset import AutoencoderEyePACSDataset
from src.feature_anomaly import FeatureStandardizer, LocalMemoryReference
from src.inpainting_dataset import retinal_field, sample_seed
from src.inpainting_experiment import sha256_file
from src.pretrained_patch_anomaly import patch_descriptors, verify_manifest

WEIGHTS = ConvNeXt_Large_Weights.IMAGENET1K_V1
CHECKPOINT_SHA256 = "ea097f822cdb2cab40905cec3949f4bdf6d6bf1d546c3ec5e43f0b1c6275e144"
RESOLUTIONS = (512, 768, 1024)
STAGE_END = {1: 1, 2: 3, 3: 5}
CHANNELS = {1: 192, 2: 384, 3: 768}
DEPTHS = (3, 3, 27)
REPRESENTATIONS = {"stage1": (1,), "stage2": (2,), "stage1_stage2": (1, 2), "stage2_stage3": (2, 3)}
MODES = ("direct", "neighborhood")
PATCH_COUNTS = (32, 64, 128)


@dataclass(frozen=True)
class Geometry:
    stride: int
    first_center: float
    receptive_field: int


def feature_geometry():
    """Pixel-index coordinates. The first image pixel center is at coordinate 0."""
    stride, center, rf = 4, 1.5, 4
    result = {}
    for stage, blocks in enumerate(DEPTHS, 1):
        if stage > 1:
            center += stride / 2
            rf += stride
            stride *= 2
        rf += blocks * 6 * stride
        result[stage] = Geometry(stride, center, rf)
    return result


GEOMETRY = feature_geometry()


@dataclass(frozen=True)
class Budget:
    references: int
    patches: int
    size: int

    @property
    def name(self):
        return f"r{self.references}_p{self.patches}_b{self.size}"

    def __post_init__(self):
        if min(self.references, self.patches, self.size) < 1 or self.size > self.references * self.patches:
            raise ValueError("Bank size must fit within the requested candidate count")


def verify_checkpoint(path: Path, expected_sha256: str):
    if expected_sha256 != CHECKPOINT_SHA256:
        raise ValueError("Expected the full official checkpoint SHA-256")
    if sha256_file(path) != expected_sha256:
        raise ValueError("ConvNeXt-Large checkpoint SHA-256 does not match the official snapshot")


class FrozenConvNeXt(nn.Module):
    def __init__(self, model, stages):
        super().__init__()
        self.stages = tuple(sorted(set(stages)))
        total = sum(p.numel() for p in model.parameters())
        modules = list(model.features.children())
        module_counts = [sum(p.numel() for p in module.parameters()) for module in modules]
        self.parameter_counts = {
            "complete_architecture": total,
            "native_stages": {stage: {"stage_block_parameters": module_counts[end],
                                      "cumulative_parameters_from_input": sum(module_counts[:end+1])}
                              for stage, end in STAGE_END.items()},
            "run_retained_parameters": sum(module_counts[:STAGE_END[self.stages[-1]]+1]),
        }
        self.features = nn.ModuleList(modules[:STAGE_END[self.stages[-1]]+1])
        transform = WEIGHTS.transforms()
        self.register_buffer("mean", torch.tensor(transform.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(transform.std).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    def forward(self, rgb):
        h, w = rgb.shape[-2:]
        if rgb.ndim != 4 or rgb.shape[1] != 3 or h % 16 or w % 16:
            raise ValueError("Expected BCHW RGB aligned to the native stage-3 stride")
        feature = ((rgb - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
        result = {}
        for index, block in enumerate(self.features):
            feature = block(feature)
            for stage in self.stages:
                if index == STAGE_END[stage]:
                    stride = GEOMETRY[stage].stride
                    if feature.shape[1:] != (CHANNELS[stage], h // stride, w // stride):
                        raise ValueError(f"Unexpected ConvNeXt stage {stage} geometry: {feature.shape}")
                    result[stage] = feature
        return result


def load_encoder(path: Path, expected_sha256: str, stages, device):
    verify_checkpoint(path, expected_sha256)
    # Allocate only checkpoint-backed parameters, then retain only the requested feature prefix.
    with torch.device("meta"):
        complete = convnext_large(weights=None)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    complete.load_state_dict(state, strict=True, assign=True)
    if sum(p.numel() for p in complete.parameters()) != WEIGHTS.meta["num_params"]:
        raise ValueError("Unexpected parameter count for the official ConvNeXt-Large")
    return FrozenConvNeXt(complete, stages).to(device=device, memory_format=torch.channels_last).eval()


def align_maps(features, source: Geometry, target: Geometry, target_hw):
    """Resample float32 feature patch centers on the finer target lattice."""
    if source == target and features.shape[-2:] == target_hw:
        return features
    axes = []
    for size, source_size in zip(target_hw, features.shape[-2:]):
        pixels = target.first_center + target.stride * torch.arange(size, device=features.device)
        source_index = (pixels - source.first_center) / source.stride
        axes.append(2 * source_index / max(source_size - 1, 1) - 1)
    yy, xx = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None].expand(features.shape[0], -1, -1, -1)
    return F.grid_sample(features.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)


def make_embeddings(features, specs):
    """Use each native stage once per descriptor mode before alignment."""
    by_stage = {}
    for stages, mode in specs:
        for stage in stages:
            if mode not in MODES:
                raise ValueError(f"Unknown descriptor mode {mode}")
            key = (stage, mode)
            if key not in by_stage:
                native = features[stage].float()
                by_stage[key] = native if mode == "direct" else patch_descriptors(native)
    result = {}
    for stages, mode in specs:
        first = stages[0]
        target = by_stage[(first, mode)]
        if len(stages) == 2:
            second = stages[1]
            aligned = align_maps(by_stage[(second, mode)], GEOMETRY[second], GEOMETRY[first], target.shape[-2:])
            target = torch.cat((target, aligned), dim=1)
        result[(stages, mode)] = target
    return result


def eligible_cells(fov, stride):
    """Test the nominal stride-cell footprint, independent of theoretical RF."""
    if fov.ndim != 4 or fov.shape[1] != 1 or any(size % stride for size in fov.shape[-2:]):
        raise ValueError("FOV must be B1HW and tiled completely by the geometric cells")
    return F.avg_pool2d(fov.float(), stride, stride=stride)[:, 0].eq(1)


def nested_reference_order(canonical, archived, validation, count, seed):
    anchor = verify_manifest(archived, canonical, "train")
    validation = verify_manifest(validation, canonical, "val")
    healthy = canonical.loc[canonical.split.eq("train") & canonical.level.eq(0) &
                            ~canonical.image.isin(anchor.image), anchor.columns].sort_values("image")
    if count < 1 or count > len(anchor) + len(healthy):
        raise ValueError("Requested reference count falls outside the healthy training pool")
    extras = healthy.iloc[np.random.default_rng(seed).permutation(len(healthy))]
    result = verify_manifest(pd.concat([anchor, extras]).iloc[:count], canonical, "train")
    if set(result.patient_id) & set(validation.patient_id):
        raise ValueError("Healthy references and validation patients overlap")
    return result


def nested_positions(mask, eye, seed, count):
    if mask.ndim != 2 or count < 1:
        raise ValueError("Expected one eye's two-dimensional FOV grid and a positive sample size")
    ids = torch.nonzero(mask.flatten(), as_tuple=True)[0]
    if len(ids) < count:
        raise ValueError(f"{eye} has {len(ids)} eligible cells for {count} requested patches")
    order = np.random.default_rng(sample_seed(seed, eye)).permutation(len(ids))[:count]
    return ids[torch.as_tensor(order, device=ids.device)]


def nested_bank_indices(budget, seed):
    # A fixed width gives existing (reference order, patch rank) pairs the same random priority.
    priorities = np.random.default_rng(seed).random((budget.references, max(PATCH_COUNTS)))[:, :budget.patches]
    selected = np.argsort(priorities.reshape(-1), kind="stable")[:budget.size]
    return np.column_stack(np.divmod(selected, budget.patches))


def fit_nested_bank(per_eye, budget, seed):
    candidates = per_eye[:budget.references]
    if len(candidates) != budget.references or any(len(eye) < budget.patches for eye in candidates):
        raise ValueError("Candidate cache does not cover the requested reference and patch counts")
    # Partial fitting bounds host working memory and uses stable population-variance updates.
    scaler = StandardScaler()
    for start in range(0, len(candidates), 32):
        scaler.partial_fit(np.concatenate([eye[:budget.patches] for eye in candidates[start:start+32]]))
    stdev = np.sqrt(scaler.var_)
    standardizer = FeatureStandardizer(scaler.mean_, np.where(stdev < 1e-6, 1.0, stdev))
    indices = nested_bank_indices(budget, seed)
    chosen = np.stack([candidates[eye][rank] for eye, rank in indices])
    bank = standardizer.transform_numpy(chosen).astype(np.float32)
    bank /= np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-12)
    if not np.isfinite(bank).all() or not np.isfinite(stdev).all():
        raise FloatingPointError("Nonfinite standardization or memory-bank vector")
    return LocalMemoryReference(standardizer, np.ascontiguousarray(bank), True,
                                budget.references * budget.patches), indices


class ConvNeXtRetinalDataset(AutoencoderEyePACSDataset):
    def __init__(self, frame, images_dir, resolution, threshold):
        super().__init__(frame, images_dir, preprocessing="crop_resize", image_size=resolution)
        self.threshold = threshold

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["valid_mask"] = retinal_field(item["image"], self.threshold)
        return item
