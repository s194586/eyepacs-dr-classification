"""Evaluate frozen autoencoder encoder features against healthy references."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import sklearn
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import calculate_ranking_metrics  # noqa: E402
from src.autoencoder_dataset import AutoencoderEyePACSDataset  # noqa: E402
from src.autoencoder_model import ConvolutionalAutoencoder  # noqa: E402
from src.feature_anomaly import (  # noqa: E402
    LocalMemoryReference,
    MahalanobisReference,
    combine_local_feature_maps,
    extract_encoder_feature_maps,
    feature_grid_mask,
    fit_local_memory_reference,
    fit_regularized_mahalanobis,
    global_average_embeddings,
    parse_encoder_layers,
    sample_masked_local_embeddings,
    score_local_feature_maps,
)
from src.feature_visualization import save_feature_anomaly_example  # noqa: E402
from src.scoring_visualization import (  # noqa: E402
    save_binary_distributions,
    save_pr_curves,
    save_roc_curves,
    save_severity_distributions,
)
from src.splits import create_patient_level_split  # noqa: E402


METHODS = (
    "global_mahalanobis",
    "local_knn_max",
    "local_knn_top5pct_mean",
)
METHOD_DESCRIPTIONS = {
    "global_mahalanobis": (
        "Ledoit-Wolf Mahalanobis distance of standardized global encoder features"
    ),
    "local_knn_max": "Maximum local encoder-feature kNN distance",
    "local_knn_top5pct_mean": (
        "Mean of the highest 5% local encoder-feature kNN distances"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit healthy-train feature references from a frozen autoencoder encoder "
            "and evaluate the patient-separated validation split only."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "results/autoencoder/crop_resize/ae256_long_seed42/best_model.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/autoencoder_features/ae256_long_seed42"),
    )
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument(
        "--global-feature-layer",
        type=int,
        default=3,
        help="Zero-based encoder stage used for global average pooling.",
    )
    parser.add_argument(
        "--local-feature-layers",
        type=str,
        default="2,3",
        help="Comma-separated encoder stages fused for local embeddings.",
    )
    parser.add_argument(
        "--global-reference-images",
        type=int,
        default=0,
        help="Healthy train images for the global model; 0 uses all available.",
    )
    parser.add_argument("--local-reference-images", type=int, default=250)
    parser.add_argument("--patches-per-reference-image", type=int, default=32)
    parser.add_argument("--max-memory-bank-size", type=int, default=4096)
    parser.add_argument("--local-pool-kernel", type=int, default=3)
    parser.add_argument("--feature-mask-min-coverage", type=float, default=0.50)
    parser.add_argument("--knn-k", type=int, default=1)
    parser.add_argument("--query-chunk-size", type=int, default=512)
    parser.add_argument("--memory-chunk-size", type=int, default=4096)
    parser.add_argument(
        "--local-l2-normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument(
        "--heatmap-vmax",
        type=float,
        default=0.0,
        help="Shared heatmap maximum; 0 derives the 99th percentile of saved examples.",
    )
    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=None,
        help="Deterministic stratified validation subset for smoke evaluation only.",
    )
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_args(args: argparse.Namespace) -> None:
    positive = (
        "local_reference_images",
        "patches_per_reference_image",
        "max_memory_bank_size",
        "local_pool_kernel",
        "knn_k",
        "query_chunk_size",
        "memory_chunk_size",
        "batch_size",
        "examples_per_class",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.global_reference_images < 0:
        raise ValueError("--global-reference-images cannot be negative")
    if args.local_pool_kernel % 2 == 0:
        raise ValueError("--local-pool-kernel must be odd")
    if args.num_workers < 0:
        raise ValueError("Worker count cannot be negative")
    if not 0.0 <= args.feature_mask_min_coverage <= 1.0:
        raise ValueError("--feature-mask-min-coverage must be between 0 and 1")
    if args.heatmap_vmax < 0.0:
        raise ValueError("--heatmap-vmax cannot be negative")
    if args.max_validation_samples is not None and args.max_validation_samples < 2:
        raise ValueError("--max-validation-samples must be at least 2")


def validate_unused_output_directory(output_dir: Path) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output_dir}")
    if output_dir.is_dir() and next(output_dir.iterdir(), None) is not None:
        raise FileExistsError(
            "Refusing to overwrite or append to nonempty feature results: "
            f"{output_dir}"
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_image_list(images: list[str]) -> str:
    return hashlib.sha256("\n".join(images).encode("utf-8")).hexdigest()


def load_checkpoint_context(
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    if checkpoint_path.name != "best_model.pt" or not checkpoint_path.is_file():
        raise FileNotFoundError(
            "A validation-selected best_model.pt checkpoint is required: "
            f"{checkpoint_path}"
        )
    source_config_path = checkpoint_path.parent / "run_config.json"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Missing source run config: {source_config_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_type") != "best_healthy_validation_model":
        raise ValueError("Checkpoint is not the healthy-validation-selected best model")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model_state_dict")
    with source_config_path.open("r", encoding="utf-8") as file:
        source_config = json.load(file)
    return checkpoint, source_config, source_config_path


def deterministic_subset(
    data_frame: pd.DataFrame,
    count: int,
    seed: int,
) -> pd.DataFrame:
    if count <= 0 or count >= len(data_frame):
        return data_frame.reset_index(drop=True).copy()
    return data_frame.sample(n=count, random_state=seed).reset_index(drop=True)


def stratified_validation_subset(
    validation: pd.DataFrame,
    count: int,
    seed: int,
) -> pd.DataFrame:
    if count >= len(validation):
        return validation.reset_index(drop=True).copy()
    validation = validation.copy()
    validation["_order"] = np.arange(len(validation))
    allocations = {0: count // 2, 1: count - count // 2}
    selected = []
    for label, allocation in allocations.items():
        class_frame = validation[validation["binary_label"] == label]
        if class_frame.empty:
            raise RuntimeError(f"Validation has no binary label {label}")
        selected.append(
            class_frame.sample(
                n=min(allocation, len(class_frame)), random_state=seed + label
            )
        )
    return (
        pd.concat(selected)
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def prepare_data_frames(
    source_arguments: dict[str, Any],
    labels_csv: Path,
    *,
    global_reference_count: int,
    local_reference_count: int,
    maximum_validation_samples: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    labels = pd.read_csv(labels_csv)
    missing = {"image", "level"}.difference(labels.columns)
    if missing:
        raise ValueError(f"Labels CSV is missing columns: {sorted(missing)}")
    seed = int(source_arguments["seed"])
    split_frame = create_patient_level_split(
        labels,
        train_size=float(source_arguments["train_size"]),
        val_size=float(source_arguments["val_size"]),
        test_size=float(source_arguments["test_size"]),
        random_seed=seed,
    )
    healthy_train = split_frame.loc[
        (split_frame["split"] == "train") & (split_frame["level"] == 0)
    ].copy()
    validation = split_frame.loc[split_frame["split"] == "val"].copy()
    validation["binary_label"] = (validation["level"].astype(int) > 0).astype(int)
    if healthy_train.empty or set(validation["binary_label"].unique()) != {0, 1}:
        raise RuntimeError("Healthy training references or both validation classes missing")
    if set(healthy_train["patient_id"]) & set(validation["patient_id"]):
        raise RuntimeError("Patient leakage between feature references and validation")

    full_counts = {
        "healthy_train_images": len(healthy_train),
        "healthy_train_patients": healthy_train["patient_id"].nunique(),
        "validation_images": len(validation),
    }
    global_frame = deterministic_subset(
        healthy_train, global_reference_count, seed + 101
    )
    local_frame = deterministic_subset(
        healthy_train, local_reference_count, seed + 202
    )
    if maximum_validation_samples is not None:
        validation = stratified_validation_subset(
            validation, maximum_validation_samples, seed
        )
    return global_frame, local_frame, validation.reset_index(drop=True), full_counts


def make_loader(
    data_frame: pd.DataFrame,
    images_dir: Path,
    *,
    preprocessing: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> DataLoader:
    dataset = AutoencoderEyePACSDataset(
        data_frame,
        images_dir,
        preprocessing=preprocessing,
        image_size=image_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def load_frozen_model(
    checkpoint: dict[str, Any], device: torch.device
) -> ConvolutionalAutoencoder:
    model = ConvolutionalAutoencoder(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model.to(device)


@torch.inference_mode()
def inspect_encoder(
    model: ConvolutionalAutoencoder,
    image_size: int,
    device: torch.device,
) -> tuple[dict[int, list[int]], dict[int, dict[str, int]]]:
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    maps = extract_encoder_feature_maps(model, dummy, range(len(model.encoder)))
    shapes = {index: list(feature.shape[1:]) for index, feature in maps.items()}
    receptive_fields: dict[int, dict[str, int]] = {}
    receptive_field = 1
    jump = 1
    for stage_index, block in enumerate(model.encoder):
        for module in block.modules():
            if isinstance(module, torch.nn.Conv2d):
                kernel = int(module.kernel_size[0])
                stride = int(module.stride[0])
                dilation = int(module.dilation[0])
                receptive_field += (kernel - 1) * dilation * jump
                jump *= stride
        receptive_fields[stage_index] = {
            "receptive_field_pixels": receptive_field,
            "feature_stride_pixels": jump,
        }
    return shapes, receptive_fields


@torch.inference_mode()
def extract_global_references(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    *,
    layer: int,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    embeddings = []
    amp_enabled = use_amp and device.type == "cuda"
    for batch in tqdm(data_loader, desc="Global healthy references", unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            feature_map = extract_encoder_feature_maps(model, images, (layer,))[layer]
        embeddings.append(global_average_embeddings(feature_map).cpu().numpy())
    return np.concatenate(embeddings, axis=0).astype(np.float64, copy=False)


@torch.inference_mode()
def extract_local_reference_candidates(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    *,
    layers: tuple[int, ...],
    pool_kernel: int,
    patches_per_image: int,
    retinal_threshold: float,
    min_mask_coverage: float,
    device: torch.device,
    use_amp: bool,
    seed: int,
) -> np.ndarray:
    candidates = []
    random_generator = np.random.default_rng(seed)
    amp_enabled = use_amp and device.type == "cuda"
    for batch in tqdm(data_loader, desc="Local healthy references", unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            maps = extract_encoder_feature_maps(model, images, layers)
        local_map = combine_local_feature_maps(maps, layers, pool_kernel)
        valid_mask = feature_grid_mask(
            images,
            local_map.shape[-2:],
            retinal_threshold=retinal_threshold,
            min_coverage=min_mask_coverage,
        )
        candidates.append(
            sample_masked_local_embeddings(
                local_map,
                valid_mask,
                patches_per_image=patches_per_image,
                random_generator=random_generator,
            )
        )
    return np.concatenate(candidates, axis=0)


@torch.inference_mode()
def evaluate_validation(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    *,
    global_reference: MahalanobisReference,
    global_layer: int,
    local_reference: LocalMemoryReference,
    local_layers: tuple[int, ...],
    local_pool_kernel: int,
    retinal_threshold: float,
    min_mask_coverage: float,
    knn_k: int,
    query_chunk_size: int,
    memory_chunk_size: int,
    device: torch.device,
    use_amp: bool,
    examples_per_class: int,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, object]] = []
    example_counts = {0: 0, 1: 0}
    requested_layers = tuple(sorted(set((global_layer, *local_layers))))
    memory_bank = torch.from_numpy(local_reference.memory_bank).to(device)
    amp_enabled = use_amp and device.type == "cuda"

    for batch in tqdm(data_loader, desc="Feature validation", unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            maps = extract_encoder_feature_maps(model, images, requested_layers)
        global_embeddings = global_average_embeddings(maps[global_layer]).cpu().numpy()
        global_scores = global_reference.score(global_embeddings)

        local_map = combine_local_feature_maps(
            maps, local_layers, local_pool_kernel
        )
        valid_mask = feature_grid_mask(
            images,
            local_map.shape[-2:],
            retinal_threshold=retinal_threshold,
            min_coverage=min_mask_coverage,
        )
        local_scores, local_score_maps = score_local_feature_maps(
            local_map,
            valid_mask,
            local_reference,
            memory_bank,
            k=knn_k,
            query_chunk_size=query_chunk_size,
            memory_chunk_size=memory_chunk_size,
        )

        for index in range(images.shape[0]):
            label = int(batch["binary_label"][index])
            row = {
                "image": str(batch["image_name"][index]),
                "patient_id": str(batch["patient_id"][index]),
                "split": str(batch["split"][index]),
                "level": int(batch["level"][index]),
                "binary_label": label,
                "global_mahalanobis": float(global_scores[index]),
                "local_knn_max": float(local_scores["local_knn_max"][index].cpu()),
                "local_knn_top5pct_mean": float(
                    local_scores["local_knn_top5pct_mean"][index].cpu()
                ),
            }
            rows.append(row)
            if example_counts[label] < examples_per_class:
                examples.append(
                    {
                        "image": row["image"],
                        "binary_label": label,
                        "level": row["level"],
                        "original": images[index]
                        .float()
                        .cpu()
                        .permute(1, 2, 0)
                        .numpy(),
                        "local_score_map": local_score_maps[index].cpu().numpy(),
                    }
                )
                example_counts[label] += 1
    return pd.DataFrame(rows), examples


def validate_score_table(table: pd.DataFrame, expected_images: list[str]) -> None:
    required = {"image", "split", "level", "binary_label", *METHODS}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Feature score table is missing: {sorted(missing)}")
    if table["image"].astype(str).tolist() != expected_images:
        raise RuntimeError("Validation image list/order changed during feature scoring")
    if table["image"].duplicated().any() or set(table["split"].unique()) != {"val"}:
        raise RuntimeError("Duplicate or non-validation image entered feature scoring")
    if not np.isfinite(table[list(METHODS)].to_numpy(dtype=float)).all():
        raise RuntimeError("Feature scoring produced a non-finite value")


def build_comparison(table: pd.DataFrame) -> pd.DataFrame:
    labels = table["binary_label"].to_numpy(dtype=np.int64)
    prevalence = float(labels.mean())
    rows = []
    for method in METHODS:
        scores = table[method].to_numpy(dtype=np.float64)
        healthy = scores[labels == 0]
        positive = scores[labels == 1]
        metrics = calculate_ranking_metrics(labels, scores)
        rows.append(
            {
                "method": method,
                "description": METHOD_DESCRIPTIONS[method],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["pr_auc"],
                "prevalence_ap_baseline": prevalence,
                "healthy_n": healthy.size,
                "healthy_mean": healthy.mean(),
                "healthy_median": np.median(healthy),
                "dr_positive_n": positive.size,
                "dr_positive_mean": positive.mean(),
                "dr_positive_median": np.median(positive),
            }
        )
    comparison = pd.DataFrame(rows)
    comparison["roc_auc_rank"] = comparison["roc_auc"].rank(
        ascending=False, method="min"
    ).astype(int)
    comparison["average_precision_rank"] = comparison["average_precision"].rank(
        ascending=False, method="min"
    ).astype(int)
    return comparison.sort_values(
        ["roc_auc_rank", "average_precision_rank", "method"]
    ).reset_index(drop=True)


def build_severity(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for level in range(5):
            values = table.loc[table["level"] == level, method].to_numpy(dtype=float)
            rows.append(
                {
                    "method": method,
                    "level": level,
                    "n": values.size,
                    "mean": values.mean() if values.size else np.nan,
                    "median": np.median(values) if values.size else np.nan,
                    "std": values.std(ddof=1) if values.size > 1 else 0.0,
                    "q25": np.quantile(values, 0.25) if values.size else np.nan,
                    "q75": np.quantile(values, 0.75) if values.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


def markdown_comparison(comparison: pd.DataFrame) -> str:
    lines = [
        "| Method | ROC-AUC | AP | AP baseline | Healthy median | DR median |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in comparison.iterrows():
        lines.append(
            f"| {row['method']} | {row['roc_auc']:.4f} | "
            f"{row['average_precision']:.4f} | "
            f"{row['prevalence_ap_baseline']:.4f} | "
            f"{row['healthy_median']:.4f} | {row['dr_positive_median']:.4f} |"
        )
    return "\n".join(lines)


def write_analysis_summary(
    path: Path,
    *,
    comparison: pd.DataFrame,
    table: pd.DataFrame,
    full_counts: dict[str, int],
    global_reference_count: int,
    local_reference_count: int,
    global_layer: int,
    local_layers: tuple[int, ...],
    memory_size: int,
    shrinkage: float,
    image_size: int,
    receptive_fields: dict[int, dict[str, int]],
    smoke_subset: bool,
) -> None:
    best_auc = comparison.iloc[comparison["roc_auc"].argmax()]
    subset_note = (
        "This is a smoke subset; its metrics and ranks are not research results."
        if smoke_subset
        else "The complete reproduced validation split was evaluated."
    )
    layer_details = ", ".join(
        f"stage {layer}: stride {receptive_fields[layer]['feature_stride_pixels']}, "
        f"theoretical receptive field {receptive_fields[layer]['receptive_field_pixels']} px"
        for layer in sorted(set((global_layer, *local_layers)))
    )
    path.write_text(
        f"""# Frozen-encoder feature anomaly experiment

## Protocol

- Frozen autoencoder; decoder and all weights remained unchanged.
- Global reference: {global_reference_count} healthy training images only.
- Local reference: {local_reference_count} healthy training images only.
- Local standardized memory bank: {memory_size} embeddings.
- Validation: {len(table)} of {full_counts['validation_images']} images; test was not loaded.
- DR prevalence / no-skill AP baseline: {table['binary_label'].mean():.6f}.
- Higher scores were fixed as more anomalous; scores were never reversed.
- {subset_note}

Global stage-{global_layer} features were globally averaged, standardized using healthy
training data, and fitted with a Ledoit-Wolf covariance estimator (shrinkage
{shrinkage:.6f}). Local stages {local_layers} were aligned, concatenated, smoothed,
masked to retinal feature cells, standardized using healthy training patches, and
compared with the healthy memory bank using chunked k-nearest-neighbor distance.

## Validation comparison

{markdown_comparison(comparison)}

The best validation ROC-AUC was **{best_auc['method']}**
({best_auc['roc_auc']:.4f}). This is exploratory development selection, not a test-set
estimate and not evidence of improvement unless compared after the complete validation
run with the reconstruction baselines.

## Resolution and representation limits

At {image_size}x{image_size}, {layer_details}. Small DR findings can occupy only a few
input pixels. Stage-2 cells therefore mix each small finding with surrounding anatomy,
while stage 3 is coarser still. The reconstruction-trained encoder was optimized to
support average pixel recovery, not to separate lesions; fine vascular or lesion cues
may be attenuated or treated as nuisance variation. Global pooling discards spatial
locality entirely. Local kNN preserves a coarse map but may still respond mainly to the
optic disc, vessels, illumination, borders, camera differences, or blur.

Heatmaps localize feature-space dissimilarity only. Without lesion annotations they do
not identify DR lesions or biomarkers. Memory-bank sampling, layer choice, pooling,
normalization, and kNN aggregation are validation-stage design choices. No threshold
was selected and no test image was used.
""",
        encoding="utf-8",
    )


def save_figures(
    figures_dir: Path,
    table: pd.DataFrame,
    comparison: pd.DataFrame,
    examples: list[dict[str, object]],
    requested_heatmap_vmax: float,
) -> float:
    labels = table["binary_label"].to_numpy(dtype=np.int64)
    levels = table["level"].to_numpy(dtype=np.int64)
    auc_values = comparison.set_index("method")["roc_auc"].to_dict()
    ap_values = comparison.set_index("method")["average_precision"].to_dict()
    methods = list(METHODS)
    save_roc_curves(
        labels, table, methods, auc_values, figures_dir / "roc_curves.png"
    )
    save_pr_curves(
        labels,
        table,
        methods,
        ap_values,
        float(labels.mean()),
        figures_dir / "precision_recall_curves.png",
    )
    save_binary_distributions(labels, table, methods, figures_dir)
    save_severity_distributions(levels, table, methods, figures_dir)

    finite_example_scores = np.concatenate(
        [
            np.asarray(example["local_score_map"], dtype=float)[
                np.isfinite(np.asarray(example["local_score_map"], dtype=float))
            ]
            for example in examples
        ]
    )
    heatmap_vmax = requested_heatmap_vmax or float(
        np.quantile(finite_example_scores, 0.99)
    )
    heatmap_vmax = max(heatmap_vmax, np.finfo(float).eps)
    heatmap_dir = figures_dir / "feature_anomaly_heatmaps"
    for example in examples:
        save_feature_anomaly_example(
            example, heatmap_dir, heatmap_vmax=heatmap_vmax
        )
    return heatmap_vmax


def main() -> None:
    args = parse_args()
    validate_args(args)
    checkpoint_path = project_path(args.checkpoint).resolve()
    output_dir = project_path(args.output_dir).resolve()
    validate_unused_output_directory(output_dir)

    checkpoint, source_config, source_config_path = load_checkpoint_context(
        checkpoint_path
    )
    source_arguments = source_config.get("arguments")
    required_source = {
        "labels_csv",
        "images_dir",
        "preprocessing",
        "image_size",
        "train_size",
        "val_size",
        "test_size",
        "seed",
    }
    if not isinstance(source_arguments, dict) or required_source.difference(
        source_arguments
    ):
        raise ValueError("Source run config cannot reproduce the data protocol")
    labels_csv = project_path(
        args.labels_csv or Path(source_arguments["labels_csv"])
    ).resolve()
    images_dir = project_path(
        args.images_dir or Path(source_arguments["images_dir"])
    ).resolve()
    if not labels_csv.is_file() or not images_dir.is_dir():
        raise FileNotFoundError("Configured labels or image directory is unavailable")

    image_size = int(checkpoint["image_size"])
    preprocessing = str(checkpoint["preprocessing"])
    seed = int(checkpoint["seed"])
    if (
        image_size != int(source_arguments["image_size"])
        or preprocessing != str(source_arguments["preprocessing"])
        or seed != int(source_arguments["seed"])
    ):
        raise ValueError("Checkpoint and source run config disagree")
    set_seed(seed)
    device = resolve_device(args.device)
    model = load_frozen_model(checkpoint, device)
    stage_count = len(model.encoder)
    local_layers = parse_encoder_layers(args.local_feature_layers, stage_count)
    if not 0 <= args.global_feature_layer < stage_count:
        raise ValueError(
            f"--global-feature-layer must be between 0 and {stage_count - 1}"
        )
    encoder_shapes, receptive_fields = inspect_encoder(model, image_size, device)

    global_frame, local_frame, validation, full_counts = prepare_data_frames(
        source_arguments,
        labels_csv,
        global_reference_count=args.global_reference_images,
        local_reference_count=args.local_reference_images,
        maximum_validation_samples=args.max_validation_samples,
    )
    loaders = {
        "global": make_loader(
            global_frame,
            images_dir,
            preprocessing=preprocessing,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=seed + 1,
        ),
        "local": make_loader(
            local_frame,
            images_dir,
            preprocessing=preprocessing,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=seed + 2,
        ),
        "validation": make_loader(
            validation,
            images_dir,
            preprocessing=preprocessing,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=seed + 3,
        ),
    }
    retinal_threshold = float(checkpoint.get("mask_threshold", 0.02))

    global_embeddings = extract_global_references(
        model,
        loaders["global"],
        layer=args.global_feature_layer,
        device=device,
        use_amp=args.amp,
    )
    global_reference = fit_regularized_mahalanobis(global_embeddings)
    del global_embeddings
    local_candidates = extract_local_reference_candidates(
        model,
        loaders["local"],
        layers=local_layers,
        pool_kernel=args.local_pool_kernel,
        patches_per_image=args.patches_per_reference_image,
        retinal_threshold=retinal_threshold,
        min_mask_coverage=args.feature_mask_min_coverage,
        device=device,
        use_amp=args.amp,
        seed=seed + 404,
    )
    local_reference = fit_local_memory_reference(
        local_candidates,
        maximum_size=args.max_memory_bank_size,
        seed=seed + 505,
        l2_normalize=args.local_l2_normalize,
    )
    del local_candidates
    if args.knn_k > local_reference.memory_bank.shape[0]:
        raise ValueError("--knn-k exceeds the fitted memory-bank size")

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir()
    started_at = datetime.now(timezone.utc)
    start_time = time.perf_counter()
    table, examples = evaluate_validation(
        model,
        loaders["validation"],
        global_reference=global_reference,
        global_layer=args.global_feature_layer,
        local_reference=local_reference,
        local_layers=local_layers,
        local_pool_kernel=args.local_pool_kernel,
        retinal_threshold=retinal_threshold,
        min_mask_coverage=args.feature_mask_min_coverage,
        knn_k=args.knn_k,
        query_chunk_size=args.query_chunk_size,
        memory_chunk_size=args.memory_chunk_size,
        device=device,
        use_amp=args.amp,
        examples_per_class=args.examples_per_class,
    )
    elapsed_seconds = time.perf_counter() - start_time
    expected_images = validation["image"].astype(str).tolist()
    validate_score_table(table, expected_images)
    comparison = build_comparison(table)
    severity = build_severity(table)
    table.to_csv(output_dir / "per_image_scores.csv", index=False)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    severity.to_csv(output_dir / "per_severity_scores.csv", index=False)
    heatmap_vmax = save_figures(
        figures_dir, table, comparison, examples, args.heatmap_vmax
    )
    smoke_subset = len(validation) != full_counts["validation_images"]
    write_analysis_summary(
        output_dir / "analysis_summary.md",
        comparison=comparison,
        table=table,
        full_counts=full_counts,
        global_reference_count=len(global_frame),
        local_reference_count=len(local_frame),
        global_layer=args.global_feature_layer,
        local_layers=local_layers,
        memory_size=local_reference.memory_bank.shape[0],
        shrinkage=global_reference.shrinkage,
        image_size=image_size,
        receptive_fields=receptive_fields,
        smoke_subset=smoke_subset,
    )

    run_config = {
        "created_at_utc": started_at.isoformat(),
        "protocol": "frozen_autoencoder_encoder_healthy_reference_validation_only",
        "exploratory": True,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "source_run_config": str(source_config_path),
        "preprocessing": preprocessing,
        "image_size": image_size,
        "model_config": checkpoint["model_config"],
        "encoder_stage_shapes_chw": encoder_shapes,
        "encoder_receptive_fields": receptive_fields,
        "data": {
            "labels_csv": str(labels_csv),
            "images_dir": str(images_dir),
            "seed": seed,
            "full_counts": full_counts,
            "global_reference_images": len(global_frame),
            "global_reference_patients": global_frame["patient_id"].nunique(),
            "global_reference_list_sha256": sha256_image_list(
                global_frame["image"].astype(str).tolist()
            ),
            "local_reference_images": len(local_frame),
            "local_reference_patients": local_frame["patient_id"].nunique(),
            "local_reference_list_sha256": sha256_image_list(
                local_frame["image"].astype(str).tolist()
            ),
            "validation_images": len(validation),
            "validation_list_sha256": sha256_image_list(expected_images),
            "validation_smoke_subset": smoke_subset,
            "reference_split": "healthy train only",
            "evaluation_split": "validation only",
            "test_split_accessed": False,
        },
        "global_method": {
            "feature_layer": args.global_feature_layer,
            "pooling": "global_average",
            "standardization": "healthy_train_only_per_channel",
            "covariance": "LedoitWolf",
            "shrinkage": global_reference.shrinkage,
            "feature_dimension": global_reference.location.shape[0],
        },
        "local_method": {
            "feature_layers": list(local_layers),
            "alignment_grid": encoder_shapes[min(local_layers)][1:],
            "pool_kernel": args.local_pool_kernel,
            "retinal_mask_threshold": retinal_threshold,
            "feature_mask_min_coverage": args.feature_mask_min_coverage,
            "patches_per_reference_image": args.patches_per_reference_image,
            "candidate_embeddings": local_reference.candidate_count,
            "memory_bank_size": local_reference.memory_bank.shape[0],
            "memory_sampling": "deterministic_uniform_without_replacement",
            "standardization": "healthy_train_patches_only_per_channel",
            "l2_normalized": local_reference.l2_normalized,
            "knn_k": args.knn_k,
            "query_chunk_size": args.query_chunk_size,
            "memory_chunk_size": args.memory_chunk_size,
            "image_aggregations": ["maximum", "highest_5_percent_mean"],
        },
        "inference": {
            "device": str(device),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "requested_amp": args.amp,
            "effective_amp": args.amp and device.type == "cuda",
            "feature_arithmetic": "float32_after_encoder_forward",
            "torch_inference_mode": True,
            "trainable_parameters": 0,
            "validation_elapsed_seconds": elapsed_seconds,
        },
        "figures": {
            "examples_per_class": args.examples_per_class,
            "shared_heatmap_vmax": heatmap_vmax,
            "heatmap_interpretation": "feature dissimilarity, not lesion localization",
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "opencv": cv2.__version__,
        },
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )
    print("\nFrozen-encoder feature experiment complete")
    print(f"Healthy global references: {len(global_frame)}")
    print(f"Healthy local references: {len(local_frame)}")
    print(f"Validation images: {len(validation)}")
    print(f"Output: {output_dir}")
    print(
        comparison[
            ["method", "roc_auc", "average_precision", "roc_auc_rank", "average_precision_rank"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
