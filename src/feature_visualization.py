"""Figures specific to encoder feature-space anomaly localization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _rgb_to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    rgb = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _titled(panel: np.ndarray, label: str) -> np.ndarray:
    title_height = 38
    output = np.full(
        (panel.shape[0] + title_height, panel.shape[1], 3), 255, dtype=np.uint8
    )
    output[title_height:] = panel
    cv2.putText(
        output,
        label,
        (8, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    return output


def save_feature_anomaly_example(
    example: dict[str, object],
    output_dir: str | Path,
    *,
    heatmap_vmax: float,
) -> None:
    """Save original, local-distance heatmap, and overlay with one fixed scale."""
    if heatmap_vmax <= 0.0:
        raise ValueError("heatmap_vmax must be positive")
    original = np.asarray(example["original"], dtype=np.float32)
    score_map = np.asarray(example["local_score_map"], dtype=np.float32)
    valid = np.isfinite(score_map)
    filled = np.where(valid, score_map, 0.0)
    target_size = (original.shape[1], original.shape[0])
    enlarged = cv2.resize(filled, target_size, interpolation=cv2.INTER_LINEAR)
    enlarged_valid = cv2.resize(
        valid.astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    scaled = np.clip(enlarged / heatmap_vmax, 0.0, 1.0)
    heatmap = cv2.applyColorMap(
        np.round(scaled * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO
    )
    heatmap[~enlarged_valid] = (128, 128, 128)

    original_bgr = _rgb_to_bgr_uint8(original)
    overlay = cv2.addWeighted(original_bgr, 0.55, heatmap, 0.45, 0.0)
    overlay[~enlarged_valid] = original_bgr[~enlarged_valid]
    panels = np.hstack(
        [
            _titled(original_bgr, "Validation image"),
            _titled(heatmap, "Local feature kNN distance"),
            _titled(overlay, "Exploratory overlay"),
        ]
    )
    footer_height = 32
    figure = np.full(
        (panels.shape[0] + footer_height, panels.shape[1], 3),
        255,
        dtype=np.uint8,
    )
    figure[: panels.shape[0]] = panels
    image_name = str(example["image"])
    level = int(example["level"])
    cv2.putText(
        figure,
        (
            f"{image_name} | level {level} | validation | shared scale "
            f"0-{heatmap_vmax:.4f}; gray = outside feature mask"
        ),
        (8, panels.shape[0] + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    group = "healthy" if int(example["binary_label"]) == 0 else "dr_positive"
    destination = Path(output_dir) / f"feature_heatmap_{group}_{image_name}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), figure):
        raise OSError(f"Could not write feature-anomaly figure: {destination}")
