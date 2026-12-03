"""Dependency-light figures for autoencoder anomaly-score comparisons."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


_COLORS = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
)


def _bgr(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return color[2], color[1], color[0]


def _save(path: str | Path, image: np.ndarray) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), image):
        raise OSError(f"Could not write figure: {destination}")


def _canvas(title: str, width: int = 1280, height: int = 800) -> np.ndarray:
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        title,
        (70, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    return image


def _draw_xy_axes(
    image: np.ndarray,
    *,
    x_label: str,
    y_label: str,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    x_ticks: list[float] | None = None,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = 105, 85, 940, 680
    cv2.rectangle(image, (left, top), (right, bottom), (60, 60, 60), 1)
    for tick in np.linspace(0.0, 1.0, 6):
        y = int(bottom - tick * (bottom - top))
        cv2.line(image, (left - 7, y), (left, y), (60, 60, 60), 1)
        y_value = y_limits[0] + tick * (y_limits[1] - y_limits[0])
        cv2.putText(
            image,
            f"{y_value:.2g}",
            (left - 58, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )
    tick_values = (
        np.linspace(x_limits[0], x_limits[1], 6)
        if x_ticks is None
        else np.asarray(x_ticks, dtype=float)
    )
    for x_value in tick_values:
        fraction = (x_value - x_limits[0]) / (x_limits[1] - x_limits[0])
        x = int(left + fraction * (right - left))
        cv2.line(image, (x, bottom), (x, bottom + 7), (60, 60, 60), 1)
        label = str(int(x_value)) if float(x_value).is_integer() else f"{x_value:.2g}"
        cv2.putText(
            image,
            label,
            (x - 12, bottom + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (70, 70, 70),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        x_label,
        (left + 300, bottom + 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        y_label,
        (14, top - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (30, 30, 30),
        1,
        cv2.LINE_AA,
    )
    return left, top, right, bottom


def _points(
    x_values: np.ndarray,
    y_values: np.ndarray,
    bounds: tuple[int, int, int, int],
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
) -> np.ndarray:
    left, top, right, bottom = bounds
    x_scaled = (x_values - x_limits[0]) / (x_limits[1] - x_limits[0])
    y_scaled = (y_values - y_limits[0]) / (y_limits[1] - y_limits[0])
    x_pixels = left + np.clip(x_scaled, 0.0, 1.0) * (right - left)
    y_pixels = bottom - np.clip(y_scaled, 0.0, 1.0) * (bottom - top)
    return np.column_stack((x_pixels, y_pixels)).round().astype(np.int32)


def _legend(
    image: np.ndarray,
    entries: list[tuple[str, tuple[int, int, int]]],
) -> None:
    for index, (label, color) in enumerate(entries):
        y = 112 + index * 52
        cv2.line(image, (975, y), (1015, y), _bgr(color), 4, cv2.LINE_AA)
        cv2.putText(
            image,
            label,
            (1025, y + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )


def save_roc_curves(
    labels: np.ndarray,
    score_table: pd.DataFrame,
    method_names: list[str],
    auc_values: dict[str, float],
    path: str | Path,
) -> None:
    image = _canvas("Validation ROC curves - higher score = stronger anomaly")
    bounds = _draw_xy_axes(
        image,
        x_label="False-positive rate",
        y_label="True-positive rate",
        x_limits=(0.0, 1.0),
        y_limits=(0.0, 1.0),
    )
    diagonal = _points(
        np.array([0.0, 1.0]),
        np.array([0.0, 1.0]),
        bounds,
        (0.0, 1.0),
        (0.0, 1.0),
    )
    cv2.polylines(image, [diagonal], False, (170, 170, 170), 1, cv2.LINE_AA)
    entries = []
    for index, method in enumerate(method_names):
        color = _COLORS[index % len(_COLORS)]
        false_positive, true_positive, _ = roc_curve(labels, score_table[method])
        points = _points(
            false_positive,
            true_positive,
            bounds,
            (0.0, 1.0),
            (0.0, 1.0),
        )
        cv2.polylines(image, [points], False, _bgr(color), 2, cv2.LINE_AA)
        entries.append((f"{method} ({auc_values[method]:.3f})", color))
    _legend(image, entries)
    _save(path, image)


def save_pr_curves(
    labels: np.ndarray,
    score_table: pd.DataFrame,
    method_names: list[str],
    ap_values: dict[str, float],
    prevalence: float,
    path: str | Path,
) -> None:
    image = _canvas("Validation precision-recall curves")
    bounds = _draw_xy_axes(
        image,
        x_label="Recall (sensitivity)",
        y_label="Precision",
        x_limits=(0.0, 1.0),
        y_limits=(0.0, 1.0),
    )
    baseline = _points(
        np.array([0.0, 1.0]),
        np.array([prevalence, prevalence]),
        bounds,
        (0.0, 1.0),
        (0.0, 1.0),
    )
    cv2.polylines(image, [baseline], False, (170, 170, 170), 1, cv2.LINE_AA)
    entries = []
    for index, method in enumerate(method_names):
        color = _COLORS[index % len(_COLORS)]
        precision, recall, _ = precision_recall_curve(labels, score_table[method])
        points = _points(recall, precision, bounds, (0.0, 1.0), (0.0, 1.0))
        cv2.polylines(image, [points], False, _bgr(color), 2, cv2.LINE_AA)
        entries.append((f"{method} ({ap_values[method]:.3f})", color))
    entries.append((f"prevalence ({prevalence:.3f})", (170, 170, 170)))
    _legend(image, entries)
    _save(path, image)


def _normalized_scores(values: np.ndarray) -> np.ndarray:
    standard_deviation = float(np.std(values))
    if standard_deviation <= np.finfo(np.float64).eps:
        return np.zeros_like(values, dtype=np.float64)
    return (values - float(np.mean(values))) / standard_deviation


def save_binary_distributions(
    labels: np.ndarray,
    score_table: pd.DataFrame,
    method_names: list[str],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    for method in method_names:
        normalized = _normalized_scores(score_table[method].to_numpy(dtype=float))
        low, high = np.quantile(normalized, [0.005, 0.995])
        if high <= low:
            low, high = -1.0, 1.0
        bins = np.linspace(low, high, 41)
        healthy_density, _ = np.histogram(
            np.clip(normalized[labels == 0], low, high), bins=bins, density=True
        )
        dr_density, _ = np.histogram(
            np.clip(normalized[labels == 1], low, high), bins=bins, density=True
        )
        maximum_density = max(float(healthy_density.max()), float(dr_density.max()), 1e-8)
        image = _canvas(f"Validation score distribution: {method}")
        bounds = _draw_xy_axes(
            image,
            x_label="Method-wise validation z-score",
            y_label="Density",
            x_limits=(float(low), float(high)),
            y_limits=(0.0, maximum_density * 1.05),
        )
        centers = (bins[:-1] + bins[1:]) / 2.0
        for density, color in (
            (healthy_density, _COLORS[0]),
            (dr_density, _COLORS[3]),
        ):
            points = _points(
                centers,
                density,
                bounds,
                (float(low), float(high)),
                (0.0, maximum_density * 1.05),
            )
            cv2.polylines(image, [points], False, _bgr(color), 3, cv2.LINE_AA)
        _legend(image, [("Healthy (level 0)", _COLORS[0]), ("DR-positive", _COLORS[3])])
        _save(output_dir / f"binary_distribution_{method}.png", image)


def save_severity_distributions(
    levels: np.ndarray,
    score_table: pd.DataFrame,
    method_names: list[str],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    for method in method_names:
        normalized = _normalized_scores(score_table[method].to_numpy(dtype=float))
        finite_range = np.quantile(normalized, [0.005, 0.995])
        low, high = float(finite_range[0]), float(finite_range[1])
        if high <= low:
            low, high = -1.0, 1.0
        image = _canvas(f"Validation score by EyePACS level: {method}")
        bounds = _draw_xy_axes(
            image,
            x_label="Original EyePACS level",
            y_label="Method-wise validation z-score",
            x_limits=(-0.5, 4.5),
            y_limits=(low, high),
            x_ticks=[0, 1, 2, 3, 4],
        )
        left, top, right, bottom = bounds
        for level in range(5):
            values = normalized[levels == level]
            if values.size == 0:
                continue
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            iqr = q3 - q1
            lower = max(float(values.min()), float(q1 - 1.5 * iqr))
            upper = min(float(values.max()), float(q3 + 1.5 * iqr))
            center_x = int(left + ((level + 0.5) / 5.0) * (right - left))

            def y_pixel(value: float) -> int:
                scaled = (np.clip(value, low, high) - low) / (high - low)
                return int(round(bottom - scaled * (bottom - top)))

            box_half_width = 35
            cv2.line(
                image,
                (center_x, y_pixel(lower)),
                (center_x, y_pixel(upper)),
                _bgr(_COLORS[level]),
                2,
            )
            cv2.rectangle(
                image,
                (center_x - box_half_width, y_pixel(float(q3))),
                (center_x + box_half_width, y_pixel(float(q1))),
                _bgr(_COLORS[level]),
                2,
            )
            cv2.line(
                image,
                (center_x - box_half_width, y_pixel(float(median))),
                (center_x + box_half_width, y_pixel(float(median))),
                _bgr(_COLORS[level]),
                3,
            )
            cv2.putText(
                image,
                f"n={values.size}",
                (center_x - 23, bottom + 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (50, 50, 50),
                1,
                cv2.LINE_AA,
            )
        _save(output_dir / f"severity_distribution_{method}.png", image)


def _rgb_to_bgr_uint8(image: np.ndarray) -> np.ndarray:
    clipped = np.clip(image, 0.0, 1.0)
    rgb = np.round(clipped * 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _heatmap(values: np.ndarray, value_max: float) -> np.ndarray:
    scaled = np.clip(values / value_max, 0.0, 1.0)
    return cv2.applyColorMap(
        np.round(scaled * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO
    )


def _label_panel(panel: np.ndarray, label: str) -> np.ndarray:
    title_height = 38
    titled = np.full(
        (panel.shape[0] + title_height, panel.shape[1], 3), 255, dtype=np.uint8
    )
    titled[title_height:] = panel
    cv2.putText(
        titled,
        label,
        (8, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    return titled


def save_reconstruction_example(
    example: dict[str, object],
    output_dir: str | Path,
    residual_vmax: float,
) -> None:
    output_dir = Path(output_dir)
    original = np.asarray(example["original"], dtype=np.float32)
    reconstruction = np.asarray(example["reconstruction"], dtype=np.float32)
    residual = np.asarray(example["residual"], dtype=np.float32)
    mask = np.asarray(example["mask"], dtype=bool)
    image_name = str(example["image"])
    group_name = "healthy" if int(example["binary_label"]) == 0 else "dr_positive"
    level = int(example["level"])

    masked_residual = np.where(mask, residual, 0.0)
    panels = [
        _label_panel(_rgb_to_bgr_uint8(original), "Original"),
        _label_panel(_rgb_to_bgr_uint8(reconstruction), "Reconstruction"),
        _label_panel(
            _heatmap(masked_residual, residual_vmax),
            f"Residual (0-{residual_vmax:.3f})",
        ),
    ]
    reconstruction_figure = np.hstack(panels)
    cv2.putText(
        reconstruction_figure,
        f"{image_name} | level {level} | validation",
        (8, reconstruction_figure.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    _save(
        output_dir / f"reconstruction_{group_name}_{image_name}.png",
        reconstruction_figure,
    )

    patch_panels = [_label_panel(_rgb_to_bgr_uint8(original), "Original")]
    for patch_size in (16, 32):
        patch_map = np.asarray(example[f"patch{patch_size}_map"], dtype=np.float32)
        valid = np.isfinite(patch_map)
        filled = np.where(valid, patch_map, 0.0)
        enlarged = cv2.resize(
            filled,
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        enlarged_valid = cv2.resize(
            valid.astype(np.uint8),
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        patch_heatmap = _heatmap(enlarged, residual_vmax)
        patch_heatmap[~enlarged_valid] = (128, 128, 128)
        patch_panels.append(
            _label_panel(
                patch_heatmap,
                f"{patch_size}x{patch_size} patch residual",
            )
        )
    _save(
        output_dir / f"patch_maps_{group_name}_{image_name}.png",
        np.hstack(patch_panels),
    )
