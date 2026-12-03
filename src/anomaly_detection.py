"""Masked reconstruction losses and anomaly-detection metrics."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def create_retinal_mask(
    images: torch.Tensor,
    threshold: float = 0.02,
) -> torch.Tensor:
    """Create a one-channel mask that excludes near-black background pixels."""
    if images.ndim != 4:
        raise ValueError(f"Expected BCHW images, received shape {tuple(images.shape)}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Mask threshold must be between 0 and 1")
    return (images.amax(dim=1, keepdim=True) > threshold).to(images.dtype)


def masked_l1_per_sample(
    reconstructions: torch.Tensor,
    targets: torch.Tensor,
    mask_threshold: float = 0.02,
) -> torch.Tensor:
    """Calculate mean absolute reconstruction error inside the retinal mask."""
    if reconstructions.shape != targets.shape:
        raise ValueError(
            "Reconstruction and target shapes must match; received "
            f"{tuple(reconstructions.shape)} and {tuple(targets.shape)}"
        )

    mask = create_retinal_mask(targets, threshold=mask_threshold)
    absolute_error = torch.abs(reconstructions - targets)
    numerator = (absolute_error * mask).sum(dim=(1, 2, 3))
    denominator = mask.sum(dim=(1, 2, 3)) * targets.shape[1]
    return numerator / denominator.clamp_min(1.0)


def masked_l1_loss(
    reconstructions: torch.Tensor,
    targets: torch.Tensor,
    mask_threshold: float = 0.02,
) -> torch.Tensor:
    return masked_l1_per_sample(
        reconstructions,
        targets,
        mask_threshold=mask_threshold,
    ).mean()


def calculate_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float]:
    """Calculate threshold-independent anomaly ranking metrics."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be one-dimensional arrays of equal size")
    if labels.size == 0:
        raise ValueError("Cannot calculate metrics from empty arrays")
    if set(np.unique(labels)).difference({0, 1}):
        raise ValueError("labels must contain only 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("Anomaly scores must all be finite")
    if len(np.unique(labels)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
    }


def select_anomaly_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str = "f1",
) -> tuple[float, float]:
    """Select a validation threshold while preserving higher=more anomalous.

    Returns the selected threshold and the corresponding validation objective.
    Candidate thresholds are evaluated at every distinct observed score plus an
    all-negative boundary. Ties prefer the higher (more conservative) threshold.
    """
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be one-dimensional arrays of equal size")
    if labels.size == 0:
        raise ValueError("Cannot select a threshold from empty validation data")
    if not np.isfinite(scores).all():
        raise ValueError("Validation scores must all be finite")
    if set(np.unique(labels)).difference({0, 1}):
        raise ValueError("labels must contain only 0 and 1")
    if len(np.unique(labels)) < 2:
        raise ValueError("Threshold selection requires both healthy and DR samples")
    if metric not in {"f1", "balanced_accuracy"}:
        raise ValueError("metric must be 'f1' or 'balanced_accuracy'")

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    true_positives = np.cumsum(sorted_labels == 1)
    false_positives = np.cumsum(sorted_labels == 0)
    group_ends = np.flatnonzero(
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )

    tp = np.r_[0, true_positives[group_ends]].astype(np.float64)
    fp = np.r_[0, false_positives[group_ends]].astype(np.float64)
    total_positive = float((labels == 1).sum())
    total_negative = float((labels == 0).sum())
    fn = total_positive - tp
    tn = total_negative - fp

    high_boundary = np.nextafter(sorted_scores[0], np.inf)
    thresholds = np.r_[high_boundary, sorted_scores[group_ends]]

    if metric == "f1":
        denominator = 2.0 * tp + fp + fn
        objectives = np.divide(
            2.0 * tp,
            denominator,
            out=np.zeros_like(tp),
            where=denominator > 0,
        )
    else:
        sensitivity = tp / total_positive
        specificity = tn / total_negative
        objectives = (sensitivity + specificity) / 2.0

    best_index = int(np.argmax(objectives))
    return float(thresholds[best_index]), float(objectives[best_index])


def calculate_anomaly_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Calculate binary anomaly metrics using a fixed score direction."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("labels and scores must be one-dimensional arrays of equal size")
    if labels.size == 0:
        raise ValueError("Cannot calculate metrics from empty arrays")

    predictions = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator > 0 else 0.0

    ranking_metrics = calculate_ranking_metrics(labels, scores)

    return {
        **ranking_metrics,
        "f1": float(f1),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "balanced_accuracy": float((sensitivity + specificity) / 2.0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
