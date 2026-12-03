"""Procedural RGB perturbations with exact pixel support on healthy fundus images."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


FAMILIES = ("perlin", "fundus_texture", "dark_spots", "hemorrhage_like", "exudate_like")
# Pixel radii at a 512-pixel input and number of draws per image.
SHAPES = {
    "perlin": ((14, 56), (1, 3)),
    "fundus_texture": ((12, 50), (1, 3)),
    "dark_spots": ((2, 6), (4, 12)),
    "hemorrhage_like": ((5, 20), (1, 4)),
    "exudate_like": ((2, 7), (4, 10)),
}


@dataclass(frozen=True)
class CorruptionProfile:
    relative_size: tuple[float, float]
    opacity: tuple[float, float]
    contrast: tuple[float, float]
    perlin_cells: tuple[int, ...]


MATCHED = CorruptionProfile((0.85, 1.20), (0.40, 0.85), (0.75, 1.25), (2, 4, 8))
GENERALIZATION = CorruptionProfile((0.45, 0.80), (0.20, 0.60), (0.50, 0.90), (3, 5, 7))


@dataclass(frozen=True)
class Corruption:
    original: np.ndarray
    corrupted: np.ndarray
    mask: np.ndarray


def perlin_noise(shape: tuple[int, int], cells: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Sample 2-D gradient noise at pixel centers, including nondivisible sizes."""
    height, width = shape
    rows, cols = cells
    y = ((np.arange(height) + 0.5) * rows / height)[:, None]
    x = ((np.arange(width) + 0.5) * cols / width)[None, :]
    iy, ix = y.astype(int), x.astype(int)
    dy, dx = y - iy, x - ix
    angles = rng.uniform(0, 2 * np.pi, size=(rows + 1, cols + 1))
    gy, gx = np.sin(angles), np.cos(angles)

    def dot(row, col):
        return gy[iy + row, ix + col] * (dy - row) + gx[iy + row, ix + col] * (dx - col)

    def fade(t):
        return t**3 * (t * (t * 6 - 15) + 10)

    sy, sx = fade(dy), fade(dx)
    upper = dot(0, 0) * (1 - sx) + dot(0, 1) * sx
    lower = dot(1, 0) * (1 - sx) + dot(1, 1) * sx
    return (upper * (1 - sy) + lower * sy).astype(np.float32)


def _support(y, x, family, noise, rng):
    angle = rng.uniform(0, 2 * np.pi)
    a = y * np.cos(angle) + x * np.sin(angle)
    b = x * np.cos(angle) - y * np.sin(angle)
    aspect = rng.uniform(0.55, 1.0)
    radius = np.hypot(a, b / aspect)
    if family == "hemorrhage_like":
        phase = rng.uniform(0, 2 * np.pi)
        lobes = 0.19 * np.cos(3 * np.arctan2(b, a) + phase)
        return radius <= 0.82 + lobes + 0.55 * noise
    ellipse = radius <= 1
    if family in ("perlin", "fundus_texture"):
        threshold = np.quantile(noise[ellipse], rng.uniform(0.45, 0.75))
        return ellipse & (noise >= threshold)
    return ellipse


def _donor_patch(donor_rgb, integral, shape, rng, contrast):
    height, width = shape
    if height >= integral.shape[0] or width >= integral.shape[1]:
        return None
    coverage = integral[height:, width:] - integral[:-height, width:] - integral[height:, :-width] + integral[:-height, :-width]
    eligible = np.flatnonzero(coverage == height * width)
    if not len(eligible):
        return None
    top, left = divmod(int(rng.choice(eligible)), coverage.shape[1])
    texture = donor_rgb[top:top + height, left:left + width].astype(np.float32) / 255
    if rng.random() < 0.5:
        texture = texture[:, ::-1]
    if rng.random() < 0.5:
        texture = texture[::-1]
    gray = texture.mean(axis=2, keepdims=True)
    saturation = rng.uniform(0.65, 1.40)
    gain = rng.uniform(0.80, 1.30)
    shift = contrast * rng.uniform(-0.20, 0.20, size=3).astype(np.float32)
    return (gray + saturation * (texture - gray)) * gain + shift


def _procedural_texture(target, family, noise, rng, contrast):
    texture = noise[..., None]
    if family == "perlin":
        tint = rng.uniform(0.05, 0.36, size=3).astype(np.float32) * rng.choice([-1, 1])
        return target + contrast * (tint * (0.85 + 0.9 * texture) + 0.12 * texture)
    if family == "dark_spots":
        return target * (1 - np.clip(contrast * (0.55 + 0.25 * texture), 0, 0.85))
    if family == "hemorrhage_like":
        tint = np.array([0.47, 0.30, 0.18], dtype=np.float32) + texture * 0.24
        return target * (1 - np.clip(tint * contrast, 0, 0.85))
    brightness = np.array([0.98, 0.91, 0.60], dtype=np.float32) + 0.25 * texture
    return target + contrast * np.maximum(brightness - target, 0)


def corrupt_fundus(
    original: np.ndarray,
    field: np.ndarray,
    family: str,
    rng: np.random.Generator,
    profile: CorruptionProfile = MATCHED,
    donor: tuple[np.ndarray, np.ndarray] | None = None,
) -> Corruption:
    """Modify uint8 RGB inside the supplied FOV and derive support after quantization."""
    if original.dtype != np.uint8 or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("Expected an H×W×3 uint8 RGB image")
    if field.shape != original.shape[:2] or field.dtype != np.bool_:
        raise ValueError("Expected a matching boolean retinal field")
    if family not in (*FAMILIES, "clean"):
        raise ValueError(f"Unknown corruption family {family}")
    corrupted = original.copy()
    if family == "clean" or not field.any():
        return Corruption(original, corrupted, np.zeros_like(field))
    if family == "fundus_texture":
        if donor is None:
            raise ValueError("Fundus texture mixing requires a healthy RGB donor and its FOV")
        donor_rgb, donor_field = donor
        if donor_rgb.dtype != np.uint8 or donor_rgb.shape != original.shape or donor_field.shape != field.shape:
            raise ValueError("Donor RGB and FOV must match the target dimensions")
        integral = cv2.integral(donor_field.astype(np.uint8))

    height, width = field.shape
    inset = max(1, round(3 * min(height, width) / 512))
    erosion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1, 2 * inset + 1))
    interior = cv2.erode(field.astype(np.uint8), erosion_kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    candidates = np.flatnonzero(interior)
    if not len(candidates):
        return Corruption(original, corrupted, np.zeros_like(field))

    radii, counts = SHAPES[family]
    count = int(rng.integers(counts[0], counts[1] + 1))
    scale = min(height, width) / 512
    cluster_y, cluster_x = divmod(int(rng.choice(candidates)), width)
    for _ in range(count):
        cy, cx = divmod(int(rng.choice(candidates)), width)
        if family == "exudate_like":
            near_y = round(cluster_y + rng.normal(0, 18 * scale))
            near_x = round(cluster_x + rng.normal(0, 18 * scale))
            if 0 <= near_y < height and 0 <= near_x < width and interior[near_y, near_x]:
                cy, cx = near_y, near_x
        radius = max(1, round(rng.uniform(*radii) * scale * rng.uniform(*profile.relative_size)))
        extent = int(np.ceil(1.2 * radius))
        top, bottom = max(0, cy - extent), min(height, cy + extent + 1)
        left, right = max(0, cx - extent), min(width, cx + extent + 1)
        y, x = np.ogrid[top - cy:bottom - cy, left - cx:right - cx]
        crop = np.s_[top:bottom, left:right]
        cells = tuple(int(value) for value in rng.choice(profile.perlin_cells, size=2))
        noise = perlin_noise((bottom - top, right - left), cells, rng)
        mask = _support(y / radius, x / radius, family, noise, rng) & interior[crop]
        if not mask.any():
            continue

        patch = corrupted[crop]
        target = patch.astype(np.float32) / 255
        contrast = rng.uniform(*profile.contrast)
        if family == "fundus_texture":
            texture = _donor_patch(donor_rgb, integral, mask.shape, rng, contrast)
            if texture is None:
                continue
        else:
            texture = _procedural_texture(target, family, noise, rng, contrast)
        distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        opacity = rng.uniform(*profile.opacity) * (0.35 + 0.65 * distance / distance.max())
        mixed = target[mask] + opacity[mask, None] * (texture[mask] - target[mask])
        patch[mask] = np.rint(np.clip(mixed, 0, 1) * 255).astype(np.uint8)

    exact = np.any(corrupted != original, axis=2)
    return Corruption(original, corrupted, exact)
