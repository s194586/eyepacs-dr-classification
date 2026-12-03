"""Render matched comparison panels from saved RGB restoration validation bundles."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SCORE = "top_1pct_pixel_l1"
LEVELS = range(5)
PANELS_PER_LEVEL = 10
TILE = 512
CROP = 80
ZOOM = 3
MARGIN = 48
GAP = 24
WIDTH = 2 * MARGIN + 4 * TILE + 3 * GAP
HEIGHT = 1200
FULL_TOP = 183

ERROR_MAX = 0.60
ERROR_SOFTENING = 0.01
ERROR_TICKS = ("0", "0.01", "0.025", "0.05", "0.10", "0.25", "0.60")
OVERLAY_OPACITY = 0.85
OVERLAY_POWER = 1.4
COLOR_LUT = cv2.applyColorMap(
    np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_INFERNO
)[:, 0, ::-1]

PAPER = "#F5F7FA"
INK = "#172739"
MUTED = "#485A6E"
RULE = "#CCD6E0"
VESSEL_COLOR = "#56D6F1"
HOTSPOT_COLOR = "#F8B477"
Box = tuple[int, int, int, int]
Center = tuple[int, int]

@dataclass(frozen=True)
class Example:
    folder: Path
    level: int
    score: float


def read_examples(run: Path) -> list[Example]:
    evaluation = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    if evaluation["scope"] != "real" or evaluation["primary_score"] != SCORE:
        raise ValueError(f"{run} must be a real validation run scored with {SCORE}")

    folders = {path.name: path for path in (run / "examples").iterdir() if path.is_dir()}
    examples = []
    with (run / "validation_scores.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "val":
                raise ValueError("Panel inputs must contain only original validation scores")
            folder = folders.pop(row["image"], None)
            if folder is None:
                continue
            metadata = json.loads((folder / "example.json").read_text(encoding="utf-8"))
            level, score = int(row["level"]), float(row[SCORE])
            if (metadata["image"] != folder.name or metadata["level"] != level
                    or not math.isclose(score, metadata[SCORE], rel_tol=1e-6, abs_tol=1e-9)):
                raise ValueError(f"{folder.name} does not match the validation scores")
            examples.append(Example(folder, level, score))

    counts = Counter(example.level for example in examples)
    if folders or counts != {level: PANELS_PER_LEVEL for level in LEVELS}:
        raise ValueError(f"Expected {PANELS_PER_LEVEL} matched bundles per DR level, got {dict(counts)}")
    return sorted(examples, key=lambda example: example.level)


def load_bundle(folder: Path) -> tuple[Image.Image, Image.Image, np.ndarray, np.ndarray]:
    with Image.open(folder / "original_rgb.png") as original_file:
        original = original_file.convert("RGB")
    with Image.open(folder / "reconstruction_rgb.png") as restored_file:
        restored = restored_file.convert("RGB")
    with np.load(folder / "maps.npz") as maps:
        field, residual = maps["field"], maps["absolute_residual"]
    if (original.size != (TILE, TILE) or restored.size != original.size or field.dtype != np.bool_
            or field.shape != (TILE, TILE) or residual.shape != field.shape):
        raise ValueError(f"Bundle dimensions do not match the native {TILE}px panel tiles in {folder}")
    if not np.isfinite(residual[field]).all():
        raise ValueError(f"Nonfinite in-field residuals in {folder}")
    return original, restored, field, residual


def mean_window(values: np.ndarray, size: int) -> np.ndarray:
    return cv2.boxFilter(values, cv2.CV_32F, (size, size), borderType=cv2.BORDER_CONSTANT)


@lru_cache(maxsize=1)
def ridge_filters() -> tuple[tuple[np.ndarray, ...], ...]:
    yy, xx = np.mgrid[-16:17, -16:17].astype(np.float32)
    filters = []
    for angle in np.linspace(0, np.pi, 16, endpoint=False):
        along = xx * np.cos(angle) + yy * np.sin(angle)
        across = xx * np.sin(angle) - yy * np.cos(angle)
        support = np.exp(-0.5 * (along / 6.8) ** 2)
        center = support * np.exp(-0.5 * (across / 0.85) ** 2)
        center /= center.sum()
        flanks = []
        for offset in (-2.6, 2.6):
            flank = support * np.exp(-0.5 * ((across - offset) / 0.95) ** 2)
            flanks.append(flank / flank.sum() - center)
        filters.append(tuple(flanks))
    return tuple(filters)


def fine_ridges(original: np.ndarray) -> np.ndarray:
    """Favor narrow lines with brighter flanks on both sides."""
    green = original[..., 1].astype(np.float32) / 255
    ridges = np.zeros_like(green)
    for left, right in ridge_filters():
        left_contrast = cv2.filter2D(green, cv2.CV_32F, left)
        right_contrast = cv2.filter2D(green, cv2.CV_32F, right)
        np.maximum(ridges, np.minimum(left_contrast, right_contrast), out=ridges)
    return ridges


def peak_center(values: np.ndarray, eligible: np.ndarray) -> Center:
    y, x = np.unravel_index(np.argmax(np.where(eligible, values, -np.inf)), values.shape)
    return int(x), int(y)


def crop_box(center: Center) -> Box:
    x, y = center
    half = CROP // 2
    return x - half, y - half, x + half, y + half


def select_crops(
    original: np.ndarray, field: np.ndarray, residual: np.ndarray, reviewed: dict[str, Center],
) -> tuple[Box, Box]:
    # Padding the distance transform also excludes the frame boundary when it intersects the retina.
    distance = cv2.distanceTransform(np.pad(field, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    interior = distance >= 12
    coverage = mean_window(field.astype(np.float32), CROP)
    half = CROP // 2
    yy, xx = np.ogrid[:TILE, :TILE]
    in_frame = (xx >= half) & (xx <= TILE - half) & (yy >= half) & (yy <= TILE - half)
    eligible = in_frame & interior & (coverage >= 0.98)
    if not eligible.any():
        raise ValueError("No detail crop fits inside the retinal field")

    for x, y in reviewed.values():
        if not (0 <= x < TILE and 0 <= y < TILE and eligible[y, x]):
            raise ValueError(f"Reviewed crop center {(x, y)} does not fit the retinal field")

    hotspot = reviewed.get("high_error")
    if hotspot is None:
        # Favor focal residuals and downweight the retinal rim and frame boundary.
        in_field = np.where(interior, residual, 0)
        local = mean_window(in_field, 11)
        excess = np.maximum(0, local - mean_window(in_field, 47))
        focus = (0.4 * local + excess) * np.minimum(1, distance / 80)
        central = eligible & (distance >= 55)
        hotspot = peak_center(focus, central if central.any() else eligible)

    vessels = reviewed.get("vessel")
    if vessels is None:
        ridges = fine_ridges(original)
        # Limit isolated responses so the crop favors sustained vessel detail.
        cap = np.quantile(ridges[interior], 0.99)
        ridges = np.where(interior, np.minimum(ridges, cap), 0).astype(np.float32)
        detail = 0.65 * mean_window(ridges, CROP) + 0.35 * mean_window(ridges, 43)
        hot_x, hot_y = hotspot
        spaced = (np.abs(xx - hot_x) >= CROP + 30) | (np.abs(yy - hot_y) >= CROP + 30)
        separate = eligible & spaced
        vessels = peak_center(detail, separate if separate.any() else eligible)
    return crop_box(vessels), crop_box(hotspot)


def scale_error(values: np.ndarray) -> np.ndarray:
    return np.arcsinh(np.clip(values, 0, ERROR_MAX) / ERROR_SOFTENING) / math.asinh(
        ERROR_MAX / ERROR_SOFTENING
    )


def error_views(
    original: np.ndarray, field: np.ndarray, residual: np.ndarray
) -> tuple[Image.Image, Image.Image]:
    scaled = scale_error(np.where(field, residual, 0))
    heat = COLOR_LUT[np.rint(255 * scaled).astype(np.uint8)]
    heat[~field] = 0
    opacity = (OVERLAY_OPACITY * np.where(field, scaled**OVERLAY_POWER, 0))[..., None]
    overlay = np.rint(original * (1 - opacity) + heat * opacity).astype(np.uint8)
    return Image.fromarray(heat), Image.fromarray(overlay)


@lru_cache(maxsize=None)
def font(size: int, face: str = "regular"):
    filename = {"regular": "segoeui.ttf", "semibold": "seguisb.ttf", "mono": "consola.ttf"}[face]
    path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default(size=size)


def mark_crop(draw: ImageDraw.ImageDraw, box: Box, label: str, color: str) -> None:
    left, top, right, bottom = box
    bounds = (left, top, right - 1, bottom - 1)
    draw.rectangle(bounds, outline="#18212A", width=5)
    draw.rectangle(bounds, outline=color, width=2)
    tag_top = top - 27 if top >= 27 else top
    draw.rectangle((left, tag_top, left + 27, tag_top + 26), fill=color)
    draw.text((left + 14, tag_top + 13), label, font=font(19, "semibold"), fill=INK, anchor="mm")


def draw_colorbar(canvas: Image.Image, draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    ramp = COLOR_LUT[np.rint(np.linspace(0, 255, TILE)).astype(np.uint8)]
    canvas.paste(Image.fromarray(np.repeat(ramp[None], 14, axis=0)), (x, y))
    for label, position in zip(ERROR_TICKS, scale_error(np.array(ERROR_TICKS, dtype=float))):
        tick = x + round((TILE - 1) * position)
        draw.line((tick, y + 14, tick, y + 21), fill=MUTED, width=1)
        anchor = {"0": "lt", ERROR_TICKS[-1]: "rt"}.get(label, "mt")
        draw.text((tick, y + 26), label, font=font(18, "mono"), fill=INK, anchor=anchor)
    draw.text((x, y + 50), "Mean absolute RGB error  /  asinh scale", font=font(19), fill=MUTED)


def draw_detail_group(
    canvas: Image.Image, draw: ImageDraw.ImageDraw, x: int, box: Box, tiles: tuple[Image.Image, ...],
    label: str, title: str, color: str,
) -> None:
    y = 804
    width = 2 * TILE + GAP
    draw.rectangle((x, y, x + width - 1, 1140), fill="white", outline=RULE, width=1)
    draw.rounded_rectangle((x + 26, y + 14, x + 57, y + 45), radius=4, fill=color)
    draw.text((x + 42, y + 30), label, fill=INK, font=font(22, "semibold"), anchor="mm")
    draw.text((x + 70, y + 12), title, fill=INK, font=font(29, "semibold"))
    zoom_size = CROP * ZOOM
    for i, (name, tile) in enumerate(zip(("Original", "Reconstruction", "Absolute error", "Overlay"), tiles)):
        left = x + 26 + i * (zoom_size + 12)
        draw.text((left, y + 55), name, fill=MUTED, font=font(20, "semibold"))
        detail = tile.crop(box).resize((zoom_size, zoom_size), Image.Resampling.NEAREST)
        canvas.paste(detail, (left, y + 84))


def render(example: Example, path: Path, reviewed: dict[str, Center]) -> tuple[Box, Box]:
    original, restored, field, residual = load_bundle(example.folder)
    raw_rgb = np.asarray(original)
    vessels, hotspot = select_crops(raw_rgb, field, residual, reviewed)
    heat, overlay = error_views(raw_rgb, field, residual)
    annotated_overlay = overlay.copy()
    markers = ImageDraw.Draw(annotated_overlay)
    mark_crop(markers, vessels, "V", VESSEL_COLOR)
    mark_crop(markers, hotspot, "H", HOTSPOT_COLOR)

    canvas = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, WIDTH, 139), fill="white")
    draw.text((MARGIN, 27), "Restoration Autoencoder V3  /  EyePACS full validation",
              fill=MUTED, font=font(24, "semibold"))
    draw.text((MARGIN, 54), example.folder.name, fill=INK, font=font(59, "semibold"))
    draw.text((1596, 27), "Ground truth", fill=MUTED, font=font(23, "semibold"))
    draw.text((1596, 65), f"DR{example.level}", fill=INK, font=font(49, "semibold"), anchor="lt")
    draw.text((1819, 27), "Anomaly score", fill=MUTED, font=font(23, "semibold"))
    draw.text((1819, 65), f"{example.score:.6f}", fill=INK, font=font(47, "mono"), anchor="lt")
    draw.text((1819, 107), "Mean of highest 1% in-field errors", fill=MUTED, font=font(19))
    draw.line((MARGIN, 138, WIDTH - MARGIN, 138), fill=RULE)

    views = ("Original RGB", "Reconstructed RGB", "Absolute reconstruction error", "Anomaly overlay")
    for i, (title, tile) in enumerate(zip(views, (original, restored, heat, annotated_overlay))):
        x = MARGIN + i * (TILE + GAP)
        draw.text((x, 148), title, fill=INK, font=font(25, "semibold"))
        draw.rectangle((x - 1, FULL_TOP - 1, x + TILE, FULL_TOP + TILE), outline=RULE)
        canvas.paste(tile, (x, FULL_TOP))

    legend_y = FULL_TOP + TILE + 17
    draw_colorbar(canvas, draw, MARGIN + 2 * (TILE + GAP), legend_y)
    draw.text((MARGIN + 3 * (TILE + GAP), legend_y), "Same error scale  /  opacity follows error",
              fill=MUTED, font=font(20))

    tiles = (original, restored, heat, overlay)
    draw_detail_group(canvas, draw, MARGIN, vessels, tiles, "V", "Fine vessels", VESSEL_COLOR)
    draw_detail_group(canvas, draw, MARGIN + 2 * (TILE + GAP), hotspot, tiles, "H",
                      "High-error region", HOTSPOT_COLOR)
    draw.text((MARGIN, 1160), f"Native {TILE} × {TILE} px views  /  {CROP} × {CROP} px crops at {ZOOM}×",
              fill=MUTED, font=font(19), anchor="lt")
    draw.text((WIDTH - MARGIN, 1160), "Crops share the same pixel coordinates across all four views",
              fill=MUTED, font=font(19), anchor="rt")
    canvas.save(path)
    return vessels, hotspot


def read_reviewed_centers(path: Path | None, run: Path, examples: list[Example]) -> dict[str, dict[str, Center]]:
    if path is None:
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["validation_run"] != run.name or manifest["score_column"] != SCORE:
        raise ValueError("The private crop manifest belongs to a different validation run")

    levels = {example.folder.name: example.level for example in examples}
    reviewed = {}
    seen = set()
    for entry in manifest["panels"]:
        eye = entry["image"]
        if eye in seen or eye not in levels or entry["level"] != levels[eye]:
            raise ValueError("The private crop manifest must match distinct saved validation examples")
        seen.add(eye)
        centers = entry["reviewed_crop_centers"]
        if not isinstance(centers, dict) or set(centers) - {"vessel", "high_error"}:
            raise ValueError("Unexpected reviewed crop label")
        for center in centers.values():
            if (not isinstance(center, list) or len(center) != 2
                    or any(type(pixel) is not int or not 0 <= pixel < TILE for pixel in center)):
                raise ValueError("Reviewed crop centers must contain two native pixel coordinates")
        reviewed[eye] = {label: tuple(center) for label, center in centers.items()}
    return reviewed


def render_run(run: Path, crop_manifest: Path | None = None) -> Path:
    examples = read_examples(run)
    output = run / "comparison_panels"
    if output.exists():
        raise FileExistsError(f"Comparison panels already exist at {output}")

    reviewed_centers = read_reviewed_centers(crop_manifest, run, examples)
    panels = []
    with TemporaryDirectory(prefix=".comparison-panels-", dir=run) as temporary:
        staging = Path(temporary) / output.name
        for level in LEVELS:
            (staging / f"DR{level}").mkdir(parents=True)
        for example in examples:
            file = Path(f"DR{example.level}") / f"{example.folder.name}.png"
            reviewed = reviewed_centers.get(example.folder.name, {})
            vessels, hotspot = render(example, staging / file, reviewed)
            panels.append({
                "image": example.folder.name,
                "level": example.level,
                "anomaly_score": example.score,
                "file": file.as_posix(),
                "vessel_crop_xyxy": vessels,
                "high_error_crop_xyxy": hotspot,
                "reviewed_crop_centers": reviewed,
            })
        manifest = {
            "validation_run": run.name,
            "score_column": SCORE,
            "error_map": "maps.npz:absolute_residual",
            "error_units": "per-pixel mean absolute difference over RGB channels on [0, 1]",
            "colormap": "inferno",
            "error_scale": {"kind": "asinh", "min": 0, "max": ERROR_MAX, "softening": ERROR_SOFTENING},
            "overlay_opacity": {"max": OVERLAY_OPACITY, "normalized_error_power": OVERLAY_POWER},
            "crop_coordinates": "left, top, right (exclusive), bottom (exclusive) in native pixels",
            "crop_size_px": CROP,
            "crop_zoom": ZOOM,
            "crop_resampling": "nearest",
            "crop_selection": {
                "vessels": "fine dark ridges measured by directional green-channel filters",
                "high_error": "focal absolute residuals weighted toward the retinal interior",
                "reviewed_crop_centers": "manually chosen after inspecting the archived RGB images and maps",
            },
            "panels": panels,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed real validation directory with saved examples")
    parser.add_argument("--crop-manifest", type=Path, help="Private archived manifest for reviewed crop centers")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = render_run(args.run.resolve(), args.crop_manifest)
    print(f"Rendered {len(LEVELS) * PANELS_PER_LEVEL} comparison panels in {output}")


if __name__ == "__main__":
    main()
