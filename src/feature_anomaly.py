"""Frozen-encoder feature-distribution anomaly detection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from torch.nn import functional as F

from src.anomaly_detection import create_retinal_mask


@dataclass(frozen=True)
class FeatureStandardizer:
    mean: np.ndarray
    scale: np.ndarray

    def transform_numpy(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != self.mean.shape[0]:
            raise ValueError("Features do not match the fitted standardizer")
        return (features - self.mean) / self.scale


@dataclass(frozen=True)
class MahalanobisReference:
    standardizer: FeatureStandardizer
    location: np.ndarray
    precision: np.ndarray
    shrinkage: float

    def score(self, features: np.ndarray) -> np.ndarray:
        standardized = self.standardizer.transform_numpy(features)
        centered = standardized - self.location
        squared = np.einsum(
            "ni,ij,nj->n",
            centered,
            self.precision,
            centered,
            optimize=True,
        )
        return np.sqrt(np.maximum(squared, 0.0))


@dataclass(frozen=True)
class LocalMemoryReference:
    standardizer: FeatureStandardizer
    memory_bank: np.ndarray
    l2_normalized: bool
    candidate_count: int


def parse_encoder_layers(specification: str, stage_count: int) -> tuple[int, ...]:
    """Parse comma-separated zero-based encoder stage indices."""
    try:
        layers = tuple(int(value.strip()) for value in specification.split(","))
    except ValueError as error:
        raise ValueError("Encoder layers must be comma-separated integers") from error
    if not layers or any(value < 0 or value >= stage_count for value in layers):
        raise ValueError(
            f"Encoder layers must be unique indices between 0 and {stage_count - 1}"
        )
    if len(set(layers)) != len(layers):
        raise ValueError("Encoder layer indices must be unique")
    return layers


def extract_encoder_feature_maps(
    model: torch.nn.Module,
    images: torch.Tensor,
    layer_indices: Iterable[int],
) -> dict[int, torch.Tensor]:
    """Run the real sequential encoder and return requested intermediate maps."""
    requested = tuple(layer_indices)
    if not hasattr(model, "encoder"):
        raise ValueError("Model does not expose an encoder")
    stage_count = len(model.encoder)
    if not requested or any(index < 0 or index >= stage_count for index in requested):
        raise ValueError(f"Requested layer is outside encoder stages 0..{stage_count - 1}")

    model._validate_spatial_shape(images)
    outputs: dict[int, torch.Tensor] = {}
    current = images
    for index, block in enumerate(model.encoder):
        current = block(current)
        if index in requested:
            outputs[index] = current
    if set(outputs) != set(requested):
        raise RuntimeError("Not all requested encoder features were produced")
    return outputs


def global_average_embeddings(feature_map: torch.Tensor) -> torch.Tensor:
    if feature_map.ndim != 4:
        raise ValueError("Global feature map must have BCHW shape")
    return feature_map.float().mean(dim=(2, 3))


def combine_local_feature_maps(
    feature_maps: dict[int, torch.Tensor],
    layer_indices: Iterable[int],
    pool_kernel: int = 3,
) -> torch.Tensor:
    """Align selected maps to the finest grid and concatenate their channels."""
    layers = tuple(layer_indices)
    if not layers or any(layer not in feature_maps for layer in layers):
        raise ValueError("Selected local feature maps are unavailable")
    if pool_kernel <= 0 or pool_kernel % 2 == 0:
        raise ValueError("pool_kernel must be a positive odd integer")
    target_height = max(feature_maps[layer].shape[-2] for layer in layers)
    target_width = max(feature_maps[layer].shape[-1] for layer in layers)
    aligned = []
    for layer in layers:
        feature_map = feature_maps[layer].float()
        if feature_map.shape[-2:] != (target_height, target_width):
            feature_map = F.interpolate(
                feature_map,
                size=(target_height, target_width),
                mode="bilinear",
                align_corners=False,
            )
        aligned.append(feature_map)
    combined = torch.cat(aligned, dim=1)
    if pool_kernel > 1:
        combined = F.avg_pool2d(
            combined,
            kernel_size=pool_kernel,
            stride=1,
            padding=pool_kernel // 2,
        )
    return combined


def feature_grid_mask(
    images: torch.Tensor,
    grid_size: tuple[int, int],
    *,
    retinal_threshold: float,
    min_coverage: float,
) -> torch.Tensor:
    """Downsample the retinal mask and retain sufficiently covered feature cells."""
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError("min_coverage must be between 0 and 1")
    retinal_mask = create_retinal_mask(
        images.float(), threshold=retinal_threshold
    )
    coverage = F.interpolate(retinal_mask, size=grid_size, mode="area")[:, 0]
    return coverage >= min_coverage


def fit_feature_standardizer(
    features: np.ndarray,
    epsilon: float = 1e-6,
) -> FeatureStandardizer:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("At least two two-dimensional feature rows are required")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < epsilon, 1.0, scale)
    return FeatureStandardizer(mean=mean, scale=scale)


def fit_regularized_mahalanobis(features: np.ndarray) -> MahalanobisReference:
    """Fit train-only standardization and a Ledoit-Wolf Gaussian reference."""
    features = np.asarray(features, dtype=np.float64)
    standardizer = fit_feature_standardizer(features)
    standardized = standardizer.transform_numpy(features)
    estimator = LedoitWolf(assume_centered=False, store_precision=True).fit(
        standardized
    )
    if estimator.precision_ is None or not np.isfinite(estimator.precision_).all():
        raise RuntimeError("Ledoit-Wolf did not produce a finite precision matrix")
    return MahalanobisReference(
        standardizer=standardizer,
        location=estimator.location_.copy(),
        precision=estimator.precision_.copy(),
        shrinkage=float(estimator.shrinkage_),
    )


def sample_masked_local_embeddings(
    local_feature_map: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    patches_per_image: int,
    random_generator: np.random.Generator,
) -> np.ndarray:
    """Uniformly sample valid feature cells from each healthy reference image."""
    if local_feature_map.ndim != 4:
        raise ValueError("Local feature map must have BCHW shape")
    if valid_mask.shape != (
        local_feature_map.shape[0],
        local_feature_map.shape[2],
        local_feature_map.shape[3],
    ):
        raise ValueError("Local valid mask must have BHW shape")
    if patches_per_image <= 0:
        raise ValueError("patches_per_image must be positive")

    sampled = []
    for feature_map, mask in zip(local_feature_map, valid_mask):
        embeddings = feature_map.permute(1, 2, 0)[mask].detach().cpu().numpy()
        if embeddings.shape[0] == 0:
            raise ValueError("A reference image contains no valid retinal feature cells")
        selected_count = min(patches_per_image, embeddings.shape[0])
        selected = random_generator.choice(
            embeddings.shape[0], size=selected_count, replace=False
        )
        sampled.append(embeddings[selected])
    return np.concatenate(sampled, axis=0).astype(np.float32, copy=False)


def fit_local_memory_reference(
    candidates: np.ndarray,
    *,
    maximum_size: int,
    seed: int,
    l2_normalize: bool = True,
) -> LocalMemoryReference:
    """Fit train-only channel scaling and a deterministic uniform memory bank."""
    candidates = np.asarray(candidates, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[0] < 2:
        raise ValueError("At least two local candidate embeddings are required")
    if maximum_size <= 0:
        raise ValueError("maximum_size must be positive")
    standardizer = fit_feature_standardizer(candidates)
    standardized = standardizer.transform_numpy(candidates).astype(np.float32)
    if l2_normalize:
        norms = np.linalg.norm(standardized, axis=1, keepdims=True)
        standardized = standardized / np.maximum(norms, 1e-12)

    random_generator = np.random.default_rng(seed)
    if standardized.shape[0] > maximum_size:
        selected = random_generator.choice(
            standardized.shape[0], size=maximum_size, replace=False
        )
        memory_bank = standardized[selected]
    else:
        memory_bank = standardized
    return LocalMemoryReference(
        standardizer=standardizer,
        memory_bank=np.ascontiguousarray(memory_bank, dtype=np.float32),
        l2_normalized=l2_normalize,
        candidate_count=int(candidates.shape[0]),
    )


def standardize_local_feature_map(
    local_feature_map: torch.Tensor,
    reference: LocalMemoryReference,
) -> torch.Tensor:
    if local_feature_map.ndim != 4:
        raise ValueError("Local feature map must have BCHW shape")
    channels = local_feature_map.shape[1]
    if reference.standardizer.mean.shape[0] != channels:
        raise ValueError("Local feature channel count differs from reference")
    mean = torch.as_tensor(
        reference.standardizer.mean,
        device=local_feature_map.device,
        dtype=torch.float32,
    ).view(1, channels, 1, 1)
    scale = torch.as_tensor(
        reference.standardizer.scale,
        device=local_feature_map.device,
        dtype=torch.float32,
    ).view(1, channels, 1, 1)
    standardized = (local_feature_map.float() - mean) / scale
    if reference.l2_normalized:
        standardized = F.normalize(standardized, p=2.0, dim=1, eps=1e-12)
    return standardized


def chunked_knn_distances(
    queries: torch.Tensor,
    memory_bank: torch.Tensor,
    *,
    k: int = 1,
    query_chunk_size: int = 512,
    memory_chunk_size: int = 4096,
) -> torch.Tensor:
    """Return mean kNN distances without allocating the full distance matrix."""
    if queries.ndim != 2 or memory_bank.ndim != 2:
        raise ValueError("Queries and memory bank must be two-dimensional")
    if queries.shape[1] != memory_bank.shape[1]:
        raise ValueError("Query and memory-bank feature dimensions differ")
    if not 1 <= k <= memory_bank.shape[0]:
        raise ValueError("k must be between 1 and the memory-bank size")
    if query_chunk_size <= 0 or memory_chunk_size <= 0:
        raise ValueError("Chunk sizes must be positive")
    if queries.device != memory_bank.device:
        raise ValueError("Queries and memory bank must be on the same device")

    output = torch.empty(queries.shape[0], device=queries.device, dtype=torch.float32)
    for query_start in range(0, queries.shape[0], query_chunk_size):
        query_chunk = queries[
            query_start : query_start + query_chunk_size
        ].float()
        best = torch.full(
            (query_chunk.shape[0], k),
            torch.inf,
            device=queries.device,
            dtype=torch.float32,
        )
        for memory_start in range(0, memory_bank.shape[0], memory_chunk_size):
            memory_chunk = memory_bank[
                memory_start : memory_start + memory_chunk_size
            ].float()
            distances = torch.cdist(query_chunk, memory_chunk, p=2.0)
            best = torch.topk(
                torch.cat((best, distances), dim=1),
                k=k,
                dim=1,
                largest=False,
                sorted=False,
            ).values
        output[query_start : query_start + query_chunk.shape[0]] = best.mean(dim=1)
    return output


def score_local_feature_maps(
    local_feature_map: torch.Tensor,
    valid_mask: torch.Tensor,
    reference: LocalMemoryReference,
    memory_bank: torch.Tensor,
    *,
    k: int,
    query_chunk_size: int,
    memory_chunk_size: int,
    top_fraction: float = 0.05,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Score local embeddings and aggregate maximum and top-fraction distances."""
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError("top_fraction must be in (0, 1]")
    standardized = standardize_local_feature_map(local_feature_map, reference)
    if valid_mask.shape != (
        standardized.shape[0],
        standardized.shape[2],
        standardized.shape[3],
    ):
        raise ValueError("Local valid mask must have BHW shape")

    flattened = standardized.permute(0, 2, 3, 1).reshape(
        -1, standardized.shape[1]
    )
    flat_mask = valid_mask.reshape(-1)
    valid_queries = flattened[flat_mask]
    if valid_queries.shape[0] == 0:
        raise ValueError("Validation batch contains no valid retinal feature cells")
    valid_distances = chunked_knn_distances(
        valid_queries,
        memory_bank,
        k=k,
        query_chunk_size=query_chunk_size,
        memory_chunk_size=memory_chunk_size,
    )
    score_map = torch.full(
        (flattened.shape[0],),
        torch.nan,
        device=flattened.device,
        dtype=torch.float32,
    )
    score_map[flat_mask] = valid_distances
    score_map = score_map.reshape(valid_mask.shape)

    maximum_scores = []
    top_fraction_scores = []
    for image_scores, image_mask in zip(score_map, valid_mask):
        valid_scores = image_scores[image_mask]
        if valid_scores.numel() == 0:
            maximum_scores.append(image_scores.new_tensor(float("nan")))
            top_fraction_scores.append(image_scores.new_tensor(float("nan")))
            continue
        top_count = max(1, int(np.ceil(valid_scores.numel() * top_fraction)))
        maximum_scores.append(valid_scores.max())
        top_fraction_scores.append(
            torch.topk(valid_scores, k=top_count, largest=True).values.mean()
        )
    return (
        {
            "local_knn_max": torch.stack(maximum_scores),
            "local_knn_top5pct_mean": torch.stack(top_fraction_scores),
        },
        score_map,
    )
