"""Matched RGB and discrepancy-map panels for the frozen V3 investigation."""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.retinal_restoration_evaluation import _rgb8
from src.frozen_v3_scoring import FEATURE_LAYERS, PIXEL_SCORES, PRIMARY_SCORE


DISPLAY = {
    PRIMARY_SCORE: ("RGB L1", 0.30), "green_l1": ("Green L1", 0.30),
    "illum_rgb": ("RGB log local contrast", 0.60), "illum_green": ("Green log local contrast", 0.60),
    "highpass_rgb": ("RGB high-pass L1", 0.12), "highpass_green": ("Green high-pass L1", 0.12),
    **{f"{stage}_{metric}": (f"{stage} {label}", scale) for stage in FEATURE_LAYERS
       for metric, label, scale in (("euclidean", "Euclidean", 1.5), ("cosine", "cosine", 1.0))},
}


def _heatmap(values, valid, field, high):
    stride = field.shape[0] // values.shape[0]
    scale = np.arcsinh(np.clip(values * (10 / high), 0, 10)) / np.arcsinh(10)
    lut = cv2.applyColorMap(np.rint(scale * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    rgb = lut[..., ::-1].repeat(stride, axis=0).repeat(stride, axis=1)
    covered = valid.repeat(stride, axis=0).repeat(stride, axis=1)
    rgb[~(field & covered)] = 0
    return Image.fromarray(rgb)


def _grid(path, title, tiles, box=None):
    columns, tile, header, label, gutter = 4, 192, 34, 23, 5
    rows = (len(tiles) + columns - 1) // columns
    out = Image.new("RGB", (columns * (tile + gutter) + gutter, rows * (tile + label + gutter) + header),
                    "#f3f5f7")
    draw = ImageDraw.Draw(out)
    draw.text((gutter + 3, 10), title, fill="#192637")
    resampling = Image.Resampling.NEAREST if box else Image.Resampling.BOX
    for index, (text, image) in enumerate(tiles):
        row, column = divmod(index, columns)
        x, y = gutter + column * (tile + gutter), header + row * (tile + label + gutter)
        draw.text((x + 3, y + 4), text, fill="#192637")
        image = image.crop(box) if box else image
        out.paste(image.resize((tile, tile), resampling), (x, y + label))
    out.save(path)


def _tiles(first, restored, maps, valid, field, first_label):
    thumbnails = [(first_label, first), ("V3 reconstructed RGB", restored)]
    for score, (label, maximum) in DISPLAY.items():
        thumbnails.append((f"{label} [0, {maximum:g}]", _heatmap(maps[score], valid[score], field, maximum)))
    return thumbnails


def save_panel(directory, title, original, observed, restored, field, maps, valid, *, mask=None, crops=()):
    directory.mkdir(parents=True, exist_ok=False)
    original, observed, restored = (Image.fromarray(_rgb8(rgb)) for rgb in (original, observed, restored))
    tiles = _tiles(observed, restored, maps, valid, field, "Observed RGB" if mask is not None else "Original RGB")
    original.save(directory / "original_rgb.png")
    restored.save(directory / "reconstructed_rgb.png")
    if mask is not None:
        observed.save(directory / "observed_rgb.png")
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_image.save(directory / "synthetic_lesion_mask.png")
        rim = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool) & ~mask
        outline = np.array(observed)
        outline[rim] = (0, 230, 255)
        tiles[2:2] = [("Clean source RGB", original), ("Synthetic support outline", Image.fromarray(outline))]
    _grid(directory / "panel.png", title, tiles)
    for label, box in crops:
        _grid(directory / f"{label}.png", f"{title} | archived {label} crop", tiles, tuple(box))
    np.savez_compressed(directory / "native_maps.npz", field=field,
                        **({"synthetic_lesion_mask": mask} if mask is not None else {}),
                        **maps, **{f"valid_{name}": mask for name, mask in valid.items() if name not in PIXEL_SCORES})
