"""Shared checkpoint, validation provenance, reporting and plotting for frozen V2."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.anomaly_detection import calculate_ranking_metrics
from src.autoencoder_checkpoint import load_training_checkpoint
from src.inpainting_autoencoder_model import InpaintingAutoencoder
from src.inpainting_experiment import (
    ARCHITECTURE, bounded_subset, load_splits, project_path, sha256_file, split_digest,
    v2_output,
)


METADATA = ["image", "patient_id", "split", "level", "binary_label"]


def load_context(checkpoint_path, device_name, workers):
    path = project_path(checkpoint_path)
    checkpoint = load_training_checkpoint(path)
    config = checkpoint["experiment_config"].copy()
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a V2 inpainting checkpoint")
    if sha256_file(config["labels_csv"]) != config["labels_sha256"]:
        raise ValueError("Labels changed since training")
    labels = load_splits(config)
    if split_digest(labels) != config["split_sha256"]:
        raise ValueError("Split changed since training")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(config["seed"])
    model = InpaintingAutoencoder(config["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.requires_grad_(False).eval()
    provenance = {"checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
                  "checkpoint_epoch": checkpoint["last_completed_epoch"]}
    return model, labels, device, {**config, "device": device.type, "num_workers": workers}, provenance


def validation_subset(labels, limit, seed):
    validation = labels.loc[labels.split == "val", METADATA]
    if validation.empty:
        raise ValueError("No validation images in the checkpoint split")
    return validation, bounded_subset(validation, limit, seed)


def create_output(experiment, requested=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = v2_output(requested or f"results/autoencoder_v2/frozen_followup/{experiment}_{stamp}")
    # An exclusive mkdir also protects two simultaneous runs targeting the same path.
    path.mkdir(parents=True, exist_ok=False)
    return path


def metadata_row(batch, index):
    return {column: value for column, value in zip(METADATA, (
        batch["image_name"][index], batch["patient_id"][index], batch["split"][index],
        int(batch["level"][index]), int(batch["binary_label"][index]),
    ))}


def read_reference_scores(path, full_validation, used, methods):
    """Pair archived scores by eye ID and verify all patient/severity metadata."""
    table = pd.read_csv(path, dtype={"image": str, "patient_id": str}, keep_default_na=False)
    table = table.loc[:, [*METADATA, *methods]].set_index("image")
    expected = full_validation.set_index("image")
    if not table.index.is_unique or not expected.index.is_unique:
        raise ValueError("Validation image IDs must be unique for pairing")
    if set(table.index) != set(expected.index):
        raise ValueError("Archived scores do not match the full validation image list")
    columns = METADATA[1:]
    if not np.array_equal(table.loc[expected.index, columns].to_numpy(), expected[columns].to_numpy()):
        raise ValueError("Archived score metadata does not match the checkpoint split")
    if not np.isfinite(table[list(methods)].to_numpy(dtype=float)).all():
        raise ValueError("Archived validation scores must be finite")
    return table.loc[used.image, list(methods)].reset_index(drop=True).astype(float)


def _ranking(labels, scores):
    if len(labels) == 0:
        return np.full(2, np.nan)
    metrics = calculate_ranking_metrics(labels, scores)
    return np.array([metrics["roc_auc"], metrics["pr_auc"]])


def _study(frame, columns, draws, seed):
    """A single patient bootstrap supplies identical draws for paired scores."""
    usable = frame.loc[np.isfinite(frame[list(columns)]).all(axis=1)]
    labels = usable.binary_label.to_numpy()
    scores = usable[list(columns)].to_numpy(dtype=float)
    point = np.array([_ranking(labels, score) for score in scores.T])
    _, patient_codes = np.unique(usable.patient_id, return_inverse=True)
    # Group by patient once so each draw carries every included eye of that patient.
    grouped = np.argsort(patient_codes, kind="stable")
    groups = np.split(grouped, np.cumsum(np.bincount(patient_codes))[:-1]) if len(usable) else []
    rng = np.random.default_rng(seed)
    estimates = []
    if len(groups) > 1 and np.unique(labels).size == 2:
        for _ in range(draws):
            sample = np.concatenate([groups[index] for index in rng.integers(len(groups), size=len(groups))])
            if np.unique(labels[sample]).size == 2:
                estimates.append([_ranking(labels[sample], scores[sample, j])
                                  for j in range(len(columns))])
    return usable, scores, point, np.asarray(estimates).reshape(-1, len(columns), 2)


def _metric_result(point, estimates):
    limits = np.quantile(estimates, [.025, .975], axis=0).T.tolist() if len(estimates) else [None, None]
    return {metric: {"value": float(value), "ci95": interval}
            for metric, value, interval in zip(("roc_auc", "average_precision"), point, limits)}


def describe(values):
    finite = pd.Series(values).dropna()
    return {"count": len(finite), "mean": finite.mean(), "median": finite.median(),
            "std": finite.std(ddof=0), "q05": finite.quantile(.05), "q95": finite.quantile(.95)}


def score_summary(frame, name, draws, seed):
    used, _, point, estimates = _study(frame, (name,), draws, seed)
    levels = {}
    for level in range(1, 5):
        pair = used[used.level.isin((0, level))]
        levels[level] = float(_ranking(pair.binary_label, pair[name])[0])
    return {
        "count": len(used), "missing": len(frame)-len(used), "patients": used.patient_id.nunique(),
        "dr_prevalence": used.binary_label.mean(), "bootstrap_valid_draws": len(estimates),
        **_metric_result(point[0], estimates[:, 0]),
        "auc_level_0_vs_level": levels,
        "scores_by_level": {level: describe(group[name]) for level, group in frame.groupby("level")},
    }


def paired_summary(frame, before, after, draws, seed):
    used, scores, point, estimates = _study(frame, (before, after), draws, seed)
    varied = len(scores) > 1 and np.all(np.ptp(scores, axis=0) > 0)
    return {
        "reference": before, "variant": after, "count": len(used),
        "patients": used.patient_id.nunique(), "dr_prevalence": used.binary_label.mean(),
        "bootstrap_valid_draws": len(estimates),
        "reference_metrics": _metric_result(point[0], estimates[:, 0]),
        "variant_metrics": _metric_result(point[1], estimates[:, 1]),
        "delta_variant_minus_reference": _metric_result(point[1]-point[0], estimates[:, 1]-estimates[:, 0]),
        "spearman_rho": float(spearmanr(scores[:, 0], scores[:, 1]).statistic) if varied else None,
        "score_delta": describe(scores[:, 1]-scores[:, 0]),
        "max_absolute_score_delta": float(np.abs(scores[:, 1]-scores[:, 0]).max()) if len(scores) else None,
    }


def start_timer(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def elapsed_seconds(start, device):
    return start_timer(device) - start


def save_map_panels(path, original, panels):
    """Display actual map cells (nearest resize) with title, fixed scale and gray NaNs."""
    rgb = np.round(np.clip(original, 0, 1)*255).astype(np.uint8)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    images = [("Original", image)]
    for title, values, maximum in panels:
        values = cv2.resize(values.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(values)
        scaled = np.round(np.clip(np.where(valid, values, 0)/maximum, 0, 1)*255).astype(np.uint8)
        color = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
        color[~valid] = (128, 128, 128)
        images.append((f"{title} [0, {maximum:g}]", color))
    canvas = np.full((height+30, width*len(images), 3), 255, dtype=np.uint8)
    for index, (title, image) in enumerate(images):
        canvas[30:, index*width:(index+1)*width] = image
        cv2.putText(canvas, title, (index*width+8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (25, 25, 25), 1, cv2.LINE_AA)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write {path}")
