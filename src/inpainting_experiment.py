"""V2 experiment boundaries, split provenance and reusable validation reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.anomaly_detection import calculate_ranking_metrics
from src.inpainting_anomaly import masked_reconstruction
from src.inpainting_dataset import InpaintingEyePACSDataset
from src.splits import add_eye_metadata, create_patient_level_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "results" / "autoencoder_v2"
ARCHITECTURE = "convolutional_inpainting_v2"
SCORE_NAMES = ("mean", "top5pct", "patch_max", "patch_topk")


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def v2_output(path: str | Path) -> Path:
    path = project_path(path)
    if not path.is_relative_to(OUTPUT_ROOT.resolve()) or path == OUTPUT_ROOT.resolve():
        raise ValueError("Output must be a run subdirectory under results/autoencoder_v2")
    return path


def new_output(path: str | Path) -> Path:
    path = v2_output(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    """JSON null, rather than nonstandard NaN, for unavailable metrics."""
    def clean(value):
        if isinstance(value, dict):
            return {str(k): clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        if isinstance(value, np.generic):
            return value.item()
        return value
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False), encoding="utf-8")


def validate_splits(labels: pd.DataFrame) -> pd.DataFrame:
    """Derive patient IDs from image names, never trust supplied patient IDs."""
    if not {"image", "level", "split"}.issubset(labels.columns):
        raise ValueError("Need image, level and split columns")
    if labels["image"].isna().any() or labels["image"].duplicated().any():
        raise ValueError("Image IDs must be nonempty and unique")
    if not labels["level"].isin(range(5)).all():
        raise ValueError("EyePACS levels must be integers 0 through 4")
    if not labels["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Only train/val/test split names are accepted")
    # Image IDs are used as local filenames: reject directory traversal.
    if labels["image"].astype(str).str.contains(r"[/\\:]", regex=True).any():
        raise ValueError("Image IDs must be filenames without path components")
    labels = add_eye_metadata(labels)
    if (labels.groupby("patient_id")["split"].nunique() > 1).any():
        raise ValueError("Patient overlap across splits")
    return labels


def load_splits(config: dict) -> pd.DataFrame:
    labels = pd.read_csv(config["labels_csv"])
    if "split" not in labels:
        labels = create_patient_level_split(labels, random_seed=config["seed"])
    return validate_splits(labels)


def bounded_subset(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    """Deterministic proportional severity sample; retain each level if possible."""
    if limit < 0:
        raise ValueError("Subset limits cannot be negative")
    if not limit or limit >= len(frame):
        return frame.reset_index(drop=True).copy()
    groups = list(frame.groupby("level", sort=True))
    counts = np.array([len(g) for _, g in groups])
    allocation = np.ones(len(groups), dtype=int) if limit >= len(groups) else np.zeros(len(groups), dtype=int)
    for _ in range(limit-int(allocation.sum())):
        deficit = limit*counts/counts.sum()-allocation
        deficit[allocation >= counts] = -np.inf
        allocation[int(deficit.argmax())] += 1
    selected = [g.sample(n=int(n), random_state=seed+int(level))
                for (level, g), n in zip(groups, allocation) if n]
    return pd.concat(selected).sort_values("image").reset_index(drop=True)


def experiment_frames(labels: pd.DataFrame, config: dict):
    labels = validate_splits(labels)
    train = labels[(labels.split == "train") & (labels.level == 0)]
    healthy = labels[(labels.split == "val") & (labels.level == 0)]
    validation = labels[labels.split == "val"]
    frames = (
        bounded_subset(train, config["max_train_samples"], config["seed"]),
        bounded_subset(healthy, config["max_healthy_val_samples"], config["seed"]),
        bounded_subset(validation, config["max_validation_samples"], config["seed"]),
    )
    if any(f.empty for f in frames):
        raise ValueError("Need healthy training, healthy validation and diagnostic validation images")
    return frames


def make_loader(frame, config, *, training=False, generator=None, batch_size=None):
    dataset = InpaintingEyePACSDataset(
        frame, config["images_dir"], image_size=config["image_size"],
        preprocessing="crop_resize", training=training, seed=config["seed"],
        patch_size=config["patch_size"], mask_fraction=config["mask_fraction"],
        mask_threshold=config["mask_threshold"],
    )
    return DataLoader(dataset, batch_size=batch_size or config["batch_size"],
                      shuffle=training, num_workers=config["num_workers"],
                      persistent_workers=False, pin_memory=config["device"] == "cuda",
                      generator=generator or torch.Generator().manual_seed(config["seed"]))


def split_digest(labels: pd.DataFrame) -> str:
    canonical = labels[["image", "level", "patient_id", "split"]].sort_values("image")
    return hashlib.sha256(canonical.to_csv(index=False).encode()).hexdigest()


def summarize_scores(frame: pd.DataFrame) -> dict:
    summary = {"count": len(frame), "dr_prevalence": float(frame.binary_label.mean()), "scores": {}}
    for name in SCORE_NAMES:
        ranking = calculate_ranking_metrics(frame.binary_label.to_numpy(), frame[name].to_numpy())
        summary["scores"][name] = {
            "roc_auc": ranking["roc_auc"], "average_precision": ranking["pr_auc"],
            "by_binary_label": {str(level): {"count": len(group), "mean": float(group[name].mean())}
                                for level, group in frame.groupby("binary_label")},
            "by_level": {str(level): {"count": len(group), "mean": float(group[name].mean()),
                                      "median": float(group[name].median()),
                                      "std": float(group[name].std(ddof=0)),
                                      "q05": float(group[name].quantile(.05)),
                                      "q95": float(group[name].quantile(.95))}
                         for level, group in frame.groupby("level")},
        }
    summary["healthy_masked_l1"] = float(frame.loc[frame.level == 0, "mean"].mean())
    summary["dr_positive_masked_l1"] = float(frame.loc[frame.level > 0, "mean"].mean())
    return summary


def evaluate_loader(model, loader, device, config, *, patterns, pattern_batch_size,
                    use_amp=True, examples_per_level=0, mask_schedule="original"):
    """Diagnostic validation only; no gradients, threshold fitting or test reads."""
    rows, examples, saved = [], [], {}
    for batch in loader:
        if any(s != "val" for s in batch["split"]):
            raise ValueError("Anomaly evaluation accepts validation images only")
        images, valid = batch["image"].to(device), batch["valid_mask"].to(device)
        result = masked_reconstruction(
            model, images, valid, patch_size=config["patch_size"], patterns=patterns,
            pattern_batch_size=pattern_batch_size, seed=config["seed"],
            use_amp=use_amp, score_patch_size=config["score_patch_size"], top_k=config["top_k"],
            mask_schedule=mask_schedule,
        )
        for i, name in enumerate(batch["image_name"]):
            level = int(batch["level"][i])
            row = {"image": name, "patient_id": batch["patient_id"][i], "split": "val",
                   "level": level, "binary_label": int(level > 0),
                   "coverage_fraction": float(result["coverage_fraction"][i]),
                   "min_retinal_coverage": float(result["coverage"][i][valid[i]].min()),
                   "max_retinal_coverage": float(result["coverage"][i][valid[i]].max()),
                   **{k: float(v[i]) for k, v in result["scores"].items()}}
            rows.append(row)
            if saved.get(level, 0) < examples_per_level:
                saved[level] = saved.get(level, 0)+1
                examples.append({"metadata": row, "original": images[i].cpu(),
                                 **{key: result[key][i].cpu() for key in (
                                     "first_input", "first_prediction", "first_hidden",
                                     "reconstruction", "anomaly_map", "coverage")}})
    return pd.DataFrame(rows), examples
