"""Train a healthy-only autoencoder and evaluate reconstruction anomalies."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import (  # noqa: E402
    calculate_anomaly_metrics,
    calculate_ranking_metrics,
    create_retinal_mask,
    masked_l1_loss,
    masked_l1_per_sample,
    select_anomaly_threshold,
)
from src.autoencoder_checkpoint import (  # noqa: E402
    atomic_torch_save,
    build_training_checkpoint,
    load_training_checkpoint,
    restore_training_checkpoint,
    validate_experiment_config,
)
from src.autoencoder_dataset import AutoencoderEyePACSDataset  # noqa: E402
from src.autoencoder_model import ConvolutionalAutoencoder  # noqa: E402
from src.dataset import PREPROCESSING_FUNCTIONS  # noqa: E402
from src.splits import create_patient_level_split  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a convolutional autoencoder on healthy EyePACS images and "
            "evaluate masked reconstruction error as an anomaly score."
        )
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=Path("data/eyepacs_raw/trainLabels.csv"),
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/eyepacs_raw/train"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/autoencoder"),
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--preprocessing",
        choices=sorted(PREPROCESSING_FUNCTIONS),
        default="crop_resize",
    )
    parser.add_argument("--image-size", type=int, choices=(256, 512), default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Total requested epoch count, including epochs completed before resume.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help=(
            "Compute full validation ROC-AUC/AP every N epochs. Healthy validation "
            "loss is still computed every epoch."
        ),
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a last_checkpoint.pt training-state file.",
    )
    parser.add_argument(
        "--denoising-noise-std",
        type=float,
        default=0.0,
        help="Gaussian input noise standard deviation in [0,1] pixel units.",
    )
    parser.add_argument("--mask-threshold", type=float, default=0.02)
    parser.add_argument(
        "--threshold-metric",
        choices=("f1", "balanced_accuracy"),
        default="f1",
    )
    parser.add_argument("--train-size", type=float, default=0.70)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA automatic mixed precision (enabled by default).",
    )
    parser.add_argument("--num-examples-per-class", type=int, default=3)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help=(
            "Run the final test evaluation after validation selection. Disabled by "
            "default so development runs do not repeatedly inspect the test set."
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one tiny epoch on real available images and save all artifacts.",
    )
    parser.add_argument("--smoke-train-samples", type=int, default=8)
    parser.add_argument("--smoke-val-samples", type=int, default=8)
    parser.add_argument("--smoke-test-samples", type=int, default=8)
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_args(args: argparse.Namespace) -> None:
    positive_integer_names = (
        "base_channels",
        "latent_channels",
        "batch_size",
        "epochs",
        "patience",
        "eval_every",
        "num_examples_per_class",
    )
    for name in positive_integer_names:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay non-negative")
    if not 0.0 <= args.denoising_noise_std <= 1.0:
        raise ValueError("--denoising-noise-std must be between 0 and 1")
    if not 0.0 <= args.mask_threshold <= 1.0:
        raise ValueError("--mask-threshold must be between 0 and 1")
    if round(args.train_size + args.val_size + args.test_size, 6) != 1.0:
        raise ValueError("Train, validation, and test split sizes must sum to 1")
    if args.run_name and Path(args.run_name).name != args.run_name:
        raise ValueError("--run-name must be a single directory name")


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
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def assert_patient_separation(labels_df: pd.DataFrame) -> None:
    patient_sets = {
        split: set(labels_df.loc[labels_df["split"] == split, "patient_id"])
        for split in ("train", "val", "test")
    }
    overlap = (
        (patient_sets["train"] & patient_sets["val"])
        | (patient_sets["train"] & patient_sets["test"])
        | (patient_sets["val"] & patient_sets["test"])
    )
    if overlap:
        raise RuntimeError(f"Patient leakage detected for {len(overlap)} patients")


def stratified_smoke_sample(
    data_frame: pd.DataFrame,
    sample_count: int,
    seed: int,
) -> pd.DataFrame:
    if sample_count < 2:
        raise ValueError("Smoke validation and test sample counts must be at least 2")

    samples: list[pd.DataFrame] = []
    per_class = {0: sample_count // 2, 1: sample_count - sample_count // 2}
    for label, count in per_class.items():
        class_frame = data_frame[data_frame["binary_label"] == label]
        if class_frame.empty:
            raise RuntimeError(
                f"Smoke-test data has no available samples for binary label {label}"
            )
        samples.append(
            class_frame.sample(n=min(count, len(class_frame)), random_state=seed + label)
        )
    return pd.concat(samples, ignore_index=True).sample(
        frac=1.0,
        random_state=seed,
    ).reset_index(drop=True)


def prepare_data_frames(
    args: argparse.Namespace,
    labels_csv: Path,
    images_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels_df = pd.read_csv(labels_csv)
    missing_columns = {"image", "level"}.difference(labels_df.columns)
    if missing_columns:
        raise ValueError(
            f"Labels CSV is missing required columns: {sorted(missing_columns)}"
        )

    labels_df = create_patient_level_split(
        labels_df,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        random_seed=args.seed,
    )
    assert_patient_separation(labels_df)

    train_df = labels_df[
        (labels_df["split"] == "train") & (labels_df["level"] == 0)
    ].copy()
    val_df = labels_df[labels_df["split"] == "val"].copy()
    test_df = labels_df[labels_df["split"] == "test"].copy()

    if args.smoke_test:
        available_names = {path.stem for path in images_dir.glob("*.jpeg")}
        if not available_names:
            raise FileNotFoundError(
                f"Smoke test found no .jpeg images directly under {images_dir}"
            )
        train_df = train_df[train_df["image"].isin(available_names)]
        val_df = val_df[val_df["image"].isin(available_names)]
        test_df = test_df[test_df["image"].isin(available_names)]

        train_df = train_df.sample(
            n=min(args.smoke_train_samples, len(train_df)),
            random_state=args.seed,
        ).reset_index(drop=True)
        val_df = stratified_smoke_sample(
            val_df,
            args.smoke_val_samples,
            args.seed,
        )
        test_df = stratified_smoke_sample(
            test_df,
            args.smoke_test_samples,
            args.seed + 100,
        )

    val_healthy_df = val_df[val_df["level"] == 0].copy()
    if train_df.empty:
        raise RuntimeError("No healthy training images are available")
    if val_healthy_df.empty:
        raise RuntimeError("No healthy validation images are available")
    for split_name, frame in (("validation", val_df), ("test", test_df)):
        if len(frame["binary_label"].unique()) < 2:
            raise RuntimeError(f"{split_name.title()} data must contain both classes")

    return train_df, val_healthy_df, val_df, test_df


def create_loader(
    data_frame: pd.DataFrame,
    images_dir: Path,
    preprocessing: str,
    image_size: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    dataset = AutoencoderEyePACSDataset(
        labels_df=data_frame,
        images_dir=images_dir,
        preprocessing=preprocessing,
        image_size=image_size,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    noise_std: float,
    mask_threshold: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    progress = tqdm(data_loader, desc="Healthy training", leave=False)
    for batch in progress:
        targets = batch["image"].to(device, non_blocking=True)
        inputs = targets
        if noise_std > 0:
            inputs = torch.clamp(targets + torch.randn_like(targets) * noise_std, 0, 1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(inputs)
            loss = masked_l1_loss(
                reconstructions,
                targets,
                mask_threshold=mask_threshold,
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        progress.set_postfix(loss=f"{total_loss / total_samples:.5f}")

    return total_loss / total_samples


@torch.inference_mode()
def evaluate_healthy_loss(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    mask_threshold: float,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in data_loader:
        targets = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(targets)
            errors = masked_l1_per_sample(
                reconstructions,
                targets,
                mask_threshold=mask_threshold,
            )
        total_loss += errors.sum().item()
        total_samples += targets.shape[0]
    return total_loss / total_samples


@torch.inference_mode()
def score_data_loader(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    mask_threshold: float,
) -> pd.DataFrame:
    model.eval()
    records: list[dict[str, object]] = []
    for batch in tqdm(data_loader, desc="Scoring", leave=False):
        targets = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(targets)
            scores = masked_l1_per_sample(
                reconstructions,
                targets,
                mask_threshold=mask_threshold,
            )

        scores_np = scores.float().cpu().numpy()
        labels_np = batch["binary_label"].numpy()
        levels_np = batch["level"].numpy()
        for index, score in enumerate(scores_np):
            records.append(
                {
                    "image": batch["image_name"][index],
                    "patient_id": batch["patient_id"][index],
                    "split": batch["split"][index],
                    "level": int(levels_np[index]),
                    "binary_label": int(labels_np[index]),
                    "anomaly_score": float(score),
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_validation_scores(scores_df: pd.DataFrame) -> dict[str, float]:
    """Summarize one full validation inference pass without selecting a threshold."""
    required_columns = {"binary_label", "anomaly_score"}
    missing = required_columns.difference(scores_df.columns)
    if missing:
        raise ValueError(f"Validation scores are missing columns: {sorted(missing)}")

    labels = scores_df["binary_label"].to_numpy(dtype=np.int64)
    scores = scores_df["anomaly_score"].to_numpy(dtype=np.float64)
    healthy_scores = scores[labels == 0]
    dr_scores = scores[labels == 1]
    if healthy_scores.size == 0 or dr_scores.size == 0:
        raise ValueError("Full validation metrics require healthy and DR-positive samples")

    ranking_metrics = calculate_ranking_metrics(labels, scores)
    return {
        "healthy_masked_l1": float(healthy_scores.mean()),
        "dr_positive_masked_l1": float(dr_scores.mean()),
        **ranking_metrics,
    }


def should_compute_validation_metrics(
    epoch: int,
    eval_every: int,
    total_epochs: int,
) -> bool:
    """Evaluate ranking metrics initially, periodically, and at the requested end."""
    return epoch == 1 or epoch % eval_every == 0 or epoch == total_epochs


def atomic_write_history(
    history: list[dict[str, object]],
    history_path: Path,
) -> None:
    temporary_path = history_path.with_suffix(history_path.suffix + ".tmp")
    pd.DataFrame(history).to_csv(temporary_path, index=False)
    temporary_path.replace(history_path)


def save_level_analysis(scores_df: pd.DataFrame, output_dir: Path) -> None:
    summary_records: list[dict[str, float | int]] = []
    for level, group in scores_df.groupby("level", sort=True):
        scores = group["anomaly_score"]
        summary_records.append(
            {
                "level": int(level),
                "count": int(len(scores)),
                "mean": float(scores.mean()),
                "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                "min": float(scores.min()),
                "q25": float(scores.quantile(0.25)),
                "median": float(scores.median()),
                "q75": float(scores.quantile(0.75)),
                "max": float(scores.max()),
            }
        )
    pd.DataFrame(summary_records).to_csv(
        output_dir / "test_score_distribution_by_level.csv",
        index=False,
    )

    canvas = np.full((500, 1200, 3), 255, dtype=np.uint8)
    all_scores = scores_df["anomaly_score"].to_numpy(dtype=np.float64)
    score_min = float(all_scores.min())
    score_max = float(all_scores.max())
    if score_max <= score_min:
        score_max = score_min + 1e-6

    # Left panel: line histograms using shared bins for healthy and DR-positive.
    left, top, right, bottom = 70, 65, 565, 420
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 0, 0), 1)
    histogram_data: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    edges = np.linspace(score_min, score_max, 31)
    maximum_count = 1
    for label, name, color in (
        (0, "Healthy", (31, 119, 180)),
        (1, "DR-positive", (214, 39, 40)),
    ):
        values = scores_df.loc[
            scores_df["binary_label"] == label,
            "anomaly_score",
        ].to_numpy()
        counts, _ = np.histogram(values, bins=edges)
        maximum_count = max(maximum_count, int(counts.max(initial=0)))
        histogram_data.append((counts, color, name))

    centers = (edges[:-1] + edges[1:]) / 2.0
    for counts, color, name in histogram_data:
        points = []
        for center, count in zip(centers, counts):
            x = left + int((center - score_min) / (score_max - score_min) * (right - left))
            y = bottom - int(count / maximum_count * (bottom - top - 10))
            points.append((x, y))
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2)

    cv2.putText(
        canvas,
        "Test anomaly scores by binary class",
        (left, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, "Healthy", (left + 15, top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (31, 119, 180), 2, cv2.LINE_AA)
    cv2.putText(canvas, "DR-positive", (left + 115, top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (214, 39, 40), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{score_min:.4f}", (left, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{score_max:.4f}", (right - 55, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Masked L1 reconstruction error", (left + 115, bottom + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Right panel: compact boxplots for each available original EyePACS level.
    left, top, right, bottom = 680, 65, 1150, 420
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 0, 0), 1)
    levels = sorted(scores_df["level"].unique())
    for level_index, level in enumerate(levels):
        values = scores_df.loc[
            scores_df["level"] == level,
            "anomaly_score",
        ].to_numpy()
        low, q25, median, q75, high = np.quantile(
            values,
            [0.0, 0.25, 0.5, 0.75, 1.0],
        )

        def score_y(value: float) -> int:
            return bottom - int(
                (value - score_min) / (score_max - score_min) * (bottom - top)
            )

        x = left + int((level_index + 1) * (right - left) / (len(levels) + 1))
        cv2.line(canvas, (x, score_y(low)), (x, score_y(high)), (70, 70, 70), 2)
        cv2.rectangle(
            canvas,
            (x - 22, score_y(q75)),
            (x + 22, score_y(q25)),
            (31, 119, 180),
            2,
        )
        cv2.line(
            canvas,
            (x - 22, score_y(median)),
            (x + 22, score_y(median)),
            (214, 39, 40),
            2,
        )
        cv2.line(canvas, (x - 10, score_y(low)), (x + 10, score_y(low)), (70, 70, 70), 2)
        cv2.line(canvas, (x - 10, score_y(high)), (x + 10, score_y(high)), (70, 70, 70), 2)
        cv2.putText(canvas, str(level), (x - 5, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "Test scores by original EyePACS level",
        (left, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, "EyePACS level", (left + 170, bottom + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(
        str(output_dir / "anomaly_score_distributions.png"),
        cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
    )


@torch.inference_mode()
def save_reconstruction_examples(
    model: nn.Module,
    data_loader: DataLoader,
    output_dir: Path,
    device: torch.device,
    use_amp: bool,
    mask_threshold: float,
    examples_per_class: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = {0: 0, 1: 0}
    model.eval()

    for batch in data_loader:
        targets = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(targets)
        masks = create_retinal_mask(targets, threshold=mask_threshold)
        error_maps = torch.abs(reconstructions - targets).mean(dim=1, keepdim=True)
        error_maps = error_maps * masks

        for index in range(targets.shape[0]):
            label = int(batch["binary_label"][index])
            if saved[label] >= examples_per_class:
                continue

            original = targets[index].float().cpu().permute(1, 2, 0).numpy()
            reconstruction = (
                reconstructions[index].float().cpu().permute(1, 2, 0).numpy()
            )
            error_map = error_maps[index, 0].float().cpu().numpy()
            nonzero_errors = error_map[error_map > 0]
            vmax = (
                float(np.quantile(nonzero_errors, 0.99))
                if nonzero_errors.size
                else 1.0
            )
            image_name = str(batch["image_name"][index])
            level = int(batch["level"][index])
            class_name = "healthy" if label == 0 else "dr_positive"

            original_uint8 = (np.clip(original, 0, 1) * 255).astype(np.uint8)
            reconstruction_uint8 = (
                np.clip(reconstruction, 0, 1) * 255
            ).astype(np.uint8)
            normalized_error = np.clip(error_map / max(vmax, 1e-8), 0, 1)
            heatmap_bgr = cv2.applyColorMap(
                (normalized_error * 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO,
            )
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            panels = []
            for panel, title in (
                (original_uint8, "Original"),
                (reconstruction_uint8, "Reconstruction"),
                (heatmap_rgb, f"Masked error (p99={vmax:.4f})"),
            ):
                titled_panel = np.full(
                    (panel.shape[0] + 42, panel.shape[1], 3),
                    255,
                    dtype=np.uint8,
                )
                titled_panel[42:] = panel
                cv2.putText(
                    titled_panel,
                    title,
                    (10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(titled_panel)
            composite = np.hstack(panels)
            header = np.full((42, composite.shape[1], 3), 255, dtype=np.uint8)
            cv2.putText(
                header,
                f"{image_name} | EyePACS level {level}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
            composite = np.vstack((header, composite))
            cv2.imwrite(
                str(output_dir / f"{class_name}_{image_name}.png"),
                cv2.cvtColor(composite, cv2.COLOR_RGB2BGR),
            )
            saved[label] += 1

        if all(count >= examples_per_class for count in saved.values()):
            break

    if any(count == 0 for count in saved.values()):
        raise RuntimeError("Could not save examples for both healthy and DR-positive classes")


def build_experiment_config(
    args: argparse.Namespace,
    *,
    labels_csv: Path,
    images_dir: Path,
    batch_size: int,
    base_channels: int,
    latent_channels: int,
    use_amp: bool,
) -> dict[str, object]:
    """Return settings that must remain fixed for a faithful resumed run."""
    return {
        "labels_csv": str(labels_csv.resolve()),
        "images_dir": str(images_dir.resolve()),
        "preprocessing": args.preprocessing,
        "image_size": args.image_size,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "batch_size": batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "denoising_noise_std": args.denoising_noise_std,
        "mask_threshold": args.mask_threshold,
        "threshold_metric": args.threshold_metric,
        "train_size": args.train_size,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "seed": args.seed,
        "mixed_precision": use_amp,
        "smoke_test": args.smoke_test,
        "smoke_train_samples": args.smoke_train_samples,
        "smoke_val_samples": args.smoke_val_samples,
        "smoke_test_samples": args.smoke_test_samples,
    }


def save_run_config(
    args: argparse.Namespace,
    output_dir: Path,
    effective_settings: dict[str, object],
    *,
    resumed_from_epoch: int | None = None,
) -> None:
    arguments = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config_path = output_dir / "run_config.json"
    if resumed_from_epoch is not None and config_path.is_file():
        with config_path.open("r", encoding="utf-8") as file:
            run_config = json.load(file)
        run_config.setdefault("resume_events", []).append(
            {
                "resumed_at": datetime.now().isoformat(timespec="seconds"),
                "from_completed_epoch": resumed_from_epoch,
                "total_requested_epochs": effective_settings["epochs"],
                "arguments": arguments,
            }
        )
        run_config["latest_effective_settings"] = effective_settings
    else:
        run_config = {
            "arguments": arguments,
            "effective_settings": effective_settings,
            "resume_events": [],
        }

    temporary_path = config_path.with_suffix(config_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(run_config, file, indent=2)
    temporary_path.replace(config_path)


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)

    labels_csv = project_path(args.labels_csv)
    images_dir = project_path(args.images_dir)
    output_root = project_path(args.output_root)
    if not labels_csv.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    epochs = (
        args.epochs
        if not args.smoke_test or args.resume is not None
        else 1
    )
    batch_size = min(args.batch_size, 2) if args.smoke_test else args.batch_size
    num_workers = 0 if args.smoke_test else args.num_workers
    base_channels = min(args.base_channels, 8) if args.smoke_test else args.base_channels
    latent_channels = (
        min(args.latent_channels, 64) if args.smoke_test else args.latent_channels
    )

    experiment_config = build_experiment_config(
        args,
        labels_csv=labels_csv,
        images_dir=images_dir,
        batch_size=batch_size,
        base_channels=base_channels,
        latent_channels=latent_channels,
        use_amp=use_amp,
    )

    resume_checkpoint: dict[str, object] | None = None
    resumed_from_epoch: int | None = None
    if args.resume is not None:
        resume_path = project_path(args.resume).resolve()
        resume_checkpoint = load_training_checkpoint(resume_path, map_location="cpu")
        validate_experiment_config(
            resume_checkpoint["experiment_config"],
            experiment_config,
        )
        resumed_from_epoch = int(resume_checkpoint["last_completed_epoch"])
        if epochs < resumed_from_epoch:
            raise ValueError(
                f"--epochs is a total count and cannot be less than the {resumed_from_epoch} "
                "epochs already completed"
            )
        if (
            epochs > resumed_from_epoch
            and int(resume_checkpoint["epochs_without_improvement"]) >= args.patience
        ):
            raise RuntimeError(
                "The checkpoint had already reached early-stopping patience. Start a "
                "new controlled run instead of extending a stopped run."
            )
        output_dir = resume_path.parent
        if args.run_name is not None and args.run_name != output_dir.name:
            raise ValueError(
                f"--run-name {args.run_name!r} does not match resumed run "
                f"{output_dir.name!r}"
            )
        if not (output_dir / "best_model.pt").is_file():
            raise FileNotFoundError(
                f"Resumed run is missing best_model.pt: {output_dir}"
            )
    else:
        run_name = args.run_name or datetime.now().strftime(
            "smoke_%Y%m%d_%H%M%S" if args.smoke_test else "run_%Y%m%d_%H%M%S"
        )
        output_dir = output_root / args.preprocessing / run_name
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory already contains files: {output_dir}. Use a new "
                "--run-name or explicitly resume its last_checkpoint.pt."
            )
        output_dir.mkdir(parents=True, exist_ok=True)

    effective_settings: dict[str, object] = {
        "epochs": epochs,
        "eval_every": args.eval_every,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "device": str(device),
        "mixed_precision": use_amp,
        "output_dir": str(output_dir),
    }
    save_run_config(
        args,
        output_dir,
        effective_settings,
        resumed_from_epoch=resumed_from_epoch,
    )

    train_df, val_healthy_df, val_df, test_df = prepare_data_frames(
        args,
        labels_csv,
        images_dir,
    )
    print(f"Device: {device} (mixed precision: {use_amp})")
    print(f"Output: {output_dir}")
    print(f"Healthy train images: {len(train_df)}")
    print(f"Healthy validation images: {len(val_healthy_df)}")
    print(f"Threshold validation images: {len(val_df)}")
    print(f"Final test images: {len(test_df)}")
    print(f"Full validation metrics every {args.eval_every} epoch(s)")
    print(f"Final test evaluation enabled: {args.evaluate_test}")

    loader_arguments = {
        "images_dir": images_dir,
        "preprocessing": args.preprocessing,
        "image_size": args.image_size,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "seed": args.seed,
    }
    train_loader = create_loader(train_df, shuffle=True, **loader_arguments)
    val_healthy_loader = create_loader(
        val_healthy_df,
        shuffle=False,
        **loader_arguments,
    )
    val_loader = create_loader(val_df, shuffle=False, **loader_arguments)

    model = ConvolutionalAutoencoder(
        base_channels=base_channels,
        latent_channels=latent_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    writer = SummaryWriter(log_dir=output_dir / "tensorboard")

    best_model_path = output_dir / "best_model.pt"
    last_checkpoint_path = output_dir / "last_checkpoint.pt"
    history_path = output_dir / "history.csv"
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    start_epoch = 1
    best_validation_scores: pd.DataFrame | None = None

    if train_loader.generator is None:
        raise RuntimeError("Training DataLoader must expose its seeded generator")

    if resume_checkpoint is not None:
        restored = restore_training_checkpoint(
            resume_checkpoint,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            train_loader_generator=train_loader.generator,
        )
        start_epoch = restored["start_epoch"]
        best_val_loss = restored["best_val_loss"]
        best_epoch = restored["best_epoch"]
        epochs_without_improvement = restored["epochs_without_improvement"]
        history = restored["history"]
        if history and int(history[-1]["epoch"]) != restored["last_completed_epoch"]:
            raise ValueError(
                "Checkpoint history does not end at its last completed epoch"
            )
        atomic_write_history(history, history_path)
        print(
            f"Resumed completed epoch {restored['last_completed_epoch']}; "
            f"next epoch is {start_epoch}, requested total is {epochs}."
        )

    try:
        for epoch in range(start_epoch, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")
            train_loss = train_one_epoch(
                model=model,
                data_loader=train_loader,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                noise_std=args.denoising_noise_std,
                mask_threshold=args.mask_threshold,
            )

            epoch_validation_scores: pd.DataFrame | None = None
            val_dr_loss: float | None = None
            val_roc_auc: float | None = None
            val_pr_auc: float | None = None
            metrics_computed = should_compute_validation_metrics(
                epoch,
                args.eval_every,
                epochs,
            )
            if metrics_computed:
                epoch_validation_scores = score_data_loader(
                    model,
                    val_loader,
                    device,
                    use_amp,
                    args.mask_threshold,
                )
                validation_summary = summarize_validation_scores(
                    epoch_validation_scores
                )
                val_healthy_loss = validation_summary["healthy_masked_l1"]
                val_dr_loss = validation_summary["dr_positive_masked_l1"]
                val_roc_auc = validation_summary["roc_auc"]
                val_pr_auc = validation_summary["pr_auc"]
                print(
                    f"Train masked L1: {train_loss:.6f} | "
                    f"healthy val: {val_healthy_loss:.6f} | "
                    f"DR-positive val: {val_dr_loss:.6f} | "
                    f"ROC-AUC: {val_roc_auc:.4f} | AP: {val_pr_auc:.4f}"
                )
            else:
                val_healthy_loss = evaluate_healthy_loss(
                    model=model,
                    data_loader=val_healthy_loader,
                    device=device,
                    use_amp=use_amp,
                    mask_threshold=args.mask_threshold,
                )
                print(
                    f"Train masked L1: {train_loss:.6f} | "
                    f"healthy val masked L1: {val_healthy_loss:.6f} | "
                    "ranking metrics: skipped this epoch"
                )

            writer.add_scalar("loss/train_healthy", train_loss, epoch)
            writer.add_scalar("loss/validation_healthy", val_healthy_loss, epoch)
            if metrics_computed:
                writer.add_scalar("loss/validation_dr_positive", val_dr_loss, epoch)
                writer.add_scalar("validation/roc_auc", val_roc_auc, epoch)
                writer.add_scalar("validation/pr_auc", val_pr_auc, epoch)
            writer.flush()

            improved = val_healthy_loss < best_val_loss
            if improved:
                best_val_loss = val_healthy_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                atomic_torch_save(
                    {
                        "checkpoint_type": "best_healthy_validation_model",
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_healthy_loss": best_val_loss,
                        "model_config": {
                            "base_channels": base_channels,
                            "latent_channels": latent_channels,
                        },
                        "image_size": args.image_size,
                        "preprocessing": args.preprocessing,
                        "mask_threshold": args.mask_threshold,
                        "seed": args.seed,
                    },
                    best_model_path,
                )
                if epoch_validation_scores is not None:
                    best_validation_scores = epoch_validation_scores.copy()
                print(f"Saved best checkpoint: {best_model_path}")
            else:
                epochs_without_improvement += 1
                print(
                    "No healthy-validation improvement for "
                    f"{epochs_without_improvement}/{args.patience} epochs"
                )

            history.append(
                {
                    "epoch": epoch,
                    "train_healthy_masked_l1": train_loss,
                    "val_healthy_masked_l1": val_healthy_loss,
                    "val_dr_positive_masked_l1": val_dr_loss,
                    "val_roc_auc": val_roc_auc,
                    "val_pr_auc": val_pr_auc,
                    "full_validation_metrics_computed": metrics_computed,
                    "is_best_healthy_loss": improved,
                }
            )
            atomic_write_history(history, history_path)
            last_checkpoint = build_training_checkpoint(
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                history=history,
                experiment_config=experiment_config,
                train_loader_generator=train_loader.generator,
            )
            atomic_torch_save(last_checkpoint, last_checkpoint_path)
            print(f"Saved resumable state: {last_checkpoint_path}")

            if epochs_without_improvement >= args.patience:
                print("Early stopping triggered.")
                break

        if not best_model_path.is_file():
            raise RuntimeError("No best model checkpoint is available")
        checkpoint = torch.load(
            best_model_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        if best_validation_scores is not None and best_epoch == checkpoint["epoch"]:
            validation_scores = best_validation_scores
            print("Reusing full validation inference from the selected epoch.")
        else:
            validation_scores = score_data_loader(
                model,
                val_loader,
                device,
                use_amp,
                args.mask_threshold,
            )
        threshold, validation_objective = select_anomaly_threshold(
            validation_scores["binary_label"].to_numpy(),
            validation_scores["anomaly_score"].to_numpy(),
            metric=args.threshold_metric,
        )
        validation_scores["predicted_label"] = (
            validation_scores["anomaly_score"] >= threshold
        ).astype(int)
        validation_scores.to_csv(
            output_dir / "validation_scores.csv",
            index=False,
        )
        validation_metrics = calculate_anomaly_metrics(
            validation_scores["binary_label"].to_numpy(),
            validation_scores["anomaly_score"].to_numpy(),
            threshold=threshold,
        )
        pd.DataFrame(
            [
                {
                    "threshold": threshold,
                    "threshold_selection_metric": args.threshold_metric,
                    "threshold_objective": validation_objective,
                    **validation_metrics,
                }
            ]
        ).to_csv(output_dir / "validation_results.csv", index=False)

        writer.add_scalar("anomaly/validation_threshold", threshold, best_epoch)
        for metric_name, metric_value in validation_metrics.items():
            writer.add_scalar(f"validation/{metric_name}", metric_value, best_epoch)
        writer.flush()

        print("\nTraining and validation selection finished.")
        print(f"Validation-selected threshold: {threshold:.6f}")
        if args.evaluate_test:
            print("Running one opt-in final test evaluation...")
            test_loader = create_loader(test_df, shuffle=False, **loader_arguments)
            test_scores = score_data_loader(
                model,
                test_loader,
                device,
                use_amp,
                args.mask_threshold,
            )
            test_scores["predicted_label"] = (
                test_scores["anomaly_score"] >= threshold
            ).astype(int)
            test_scores.to_csv(output_dir / "test_scores.csv", index=False)

            test_metrics = calculate_anomaly_metrics(
                test_scores["binary_label"].to_numpy(),
                test_scores["anomaly_score"].to_numpy(),
                threshold=threshold,
            )
            test_results = {
                "threshold": threshold,
                "threshold_selection_metric": args.threshold_metric,
                "validation_threshold_objective": validation_objective,
                "best_epoch": best_epoch,
                "best_val_healthy_masked_l1": best_val_loss,
                **test_metrics,
            }
            pd.DataFrame([test_results]).to_csv(
                output_dir / "test_results.csv",
                index=False,
            )
            for metric_name, metric_value in test_metrics.items():
                writer.add_scalar(f"test/{metric_name}", metric_value, best_epoch)
            writer.flush()

            save_level_analysis(test_scores, output_dir)
            save_reconstruction_examples(
                model=model,
                data_loader=test_loader,
                output_dir=output_dir / "reconstruction_examples",
                device=device,
                use_amp=use_amp,
                mask_threshold=args.mask_threshold,
                examples_per_class=args.num_examples_per_class,
            )
            print(
                "Test ROC-AUC: "
                f"{test_metrics['roc_auc']:.4f} | "
                f"PR-AUC: {test_metrics['pr_auc']:.4f} | "
                f"F1: {test_metrics['f1']:.4f} | "
                f"balanced accuracy: {test_metrics['balanced_accuracy']:.4f}"
            )
        else:
            print(
                "Test evaluation skipped. This is the default for development runs; "
                "validation data alone was used for monitoring and threshold selection."
            )
        print(f"Artifacts saved to: {output_dir}")
    finally:
        writer.close()


if __name__ == "__main__":
    main()
