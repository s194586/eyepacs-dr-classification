"""Paired validation metrics and fixed-scale panels for RGB retinal restoration."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from src.retinal_restoration_comparison_data import BATCH_SIZE, IMAGE_SIZE, batch_arrays, gpu_batch
from src.retinal_restoration_diagnostics import _grayscale_gradient
from src.retinal_restoration_model import fidelity_region, region_mean, ssim_discrepancy


ROI_TYPES = ("optic_disc", "vessels")
RESIDUAL_MAX = 0.20
GRADIENT_MAX = 0.075
MAPS = ("observed_residual", "healthy_target_error", "target_gradient", "restoration_gradient", "gradient_error")


def load_rois(path: Path, names):
    annotation = json.loads(path.read_text(encoding="utf-8"))
    boxes = annotation["boxes"]
    expected = {names[index] for index in np.linspace(0, len(names) - 1, 8).round().astype(int)}
    if annotation["image_size"] != IMAGE_SIZE or set(boxes) != expected:
        raise ValueError("Anatomy boxes must match the pre-specified eight healthy validation eyes")
    for entry in boxes.values():
        for part in ROI_TYPES:
            left, top, right, bottom = entry[part]
            if not (0 <= left < right <= IMAGE_SIZE and 0 <= top < bottom <= IMAGE_SIZE):
                raise ValueError("Anatomy box exceeds the 512-pixel image")
    return boxes


def pixel_ranking(scores: torch.Tensor, mask: torch.Tensor, field: torch.Tensor):
    """Per-image ROC-AUC and AP, evaluated exactly at distinct finite score thresholds."""
    valid = field.flatten(1)
    positive = (mask & field).flatten(1)
    ordered, indices = scores.flatten(1).masked_fill(~valid, -torch.inf).sort(dim=1, descending=True)
    valid = valid.gather(1, indices)
    positive = positive.gather(1, indices)
    tp = positive.cumsum(dim=1, dtype=torch.float32)
    fp = (valid & ~positive).cumsum(dim=1, dtype=torch.float32)
    end = F.pad(ordered[:, :-1].ne(ordered[:, 1:]), (0, 1), value=True) & valid
    rank = torch.arange(1, ordered.shape[1] + 1, device=scores.device)
    last = torch.where(end, rank, 0).cummax(dim=1).values
    prev = F.pad(last[:, :-1], (1, 0), value=0)
    previous_tp = F.pad(tp, (1, 0)).gather(1, prev)
    previous_fp = F.pad(fp, (1, 0)).gather(1, prev)
    positives, negatives = tp[:, -1], fp[:, -1]
    ap = (((tp - previous_tp) * tp / rank) * end).sum(dim=1) / positives.clamp_min(1)
    auc = (((fp - previous_fp) * (tp + previous_tp) * 0.5) * end).sum(dim=1)
    auc = auc / (positives * negatives).clamp_min(1)
    undefined = (positives == 0) | (negatives == 0)
    return auc.masked_fill(undefined, torch.nan), ap.masked_fill(undefined, torch.nan)


def _mean(values, mask):
    return region_mean(values, mask).masked_fill(~mask.any(dim=(-2, -1)), torch.nan)


def _edge_stats(truth, prediction, strength, valid):
    usable = valid & strength.gt(0)
    values = strength[usable]
    if values.numel() == 0:
        return float("nan"), float("nan")
    selected = usable & strength.ge(torch.quantile(values, 0.9))
    reference, restored = truth[:, selected], prediction[:, selected]
    ratio = restored.norm(dim=0).sum() / reference.norm(dim=0).sum()
    alignment = (reference * restored).sum() / (reference.norm() * restored.norm()).clamp_min(1e-12)
    return ratio.item(), alignment.item()


def _rgb8(tensor):
    return np.rint(tensor.permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)


def save_reference_examples(root, cache, pairs, boxes):
    for profile, edits in pairs.items():
        for index, name in enumerate(cache.images):
            if name not in boxes or not boxes[name]["panel"]:
                continue
            original, observed, field, mask = batch_arrays(cache, edits, np.asarray([index]))
            if not np.array_equal(np.any(observed != original, axis=3), mask) or (mask & ~field).any():
                raise ValueError("Representative synthetic mask does not equal changed RGB support")
            path = root / profile / name
            path.mkdir(parents=True, exist_ok=False)
            for key, array in (("original_rgb", original[0]), ("observed_rgb", observed[0]),
                               ("field", field[0].astype(np.uint8) * 255), ("mask", mask[0].astype(np.uint8) * 255)):
                Image.fromarray(array).save(path / f"{key}.png")


@torch.inference_mode()
def evaluate(model, cache, pairs, boxes, device, output):
    """Measure clean reconstruction and every synthetic family on all validation eyes."""
    model.eval()
    scores, anatomy = [], []
    for profile, edits in pairs.items():
        for offset in range(0, len(cache.images), BATCH_SIZE):
            indices = np.arange(offset, min(offset + BATCH_SIZE, len(cache.images)))
            names = [cache.images[index] for index in indices]
            batch = gpu_batch(batch_arrays(cache, edits, indices), device)
            target, observed, field, mask = (batch[key] for key in ("original", "observed", "field", "mask"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(observed).float()
            if prediction.shape != target.shape or not torch.isfinite(prediction).all():
                raise FloatingPointError("Invalid validation RGB reconstruction")
            error = (prediction - target).abs().mean(dim=1)
            residual = (prediction - observed).abs().mean(dim=1)
            initial = (observed - target).abs().mean(dim=1)
            dssim = ssim_discrepancy(prediction, target)
            affected, unaffected = field & mask, field & ~mask
            windows = F.avg_pool2d(unaffected.float()[:, None], 11, stride=1, padding=5)[:, 0].eq(1)
            valid = fidelity_region(field)
            gradient, restored_gradient = _grayscale_gradient(target), _grayscale_gradient(prediction)
            strengths, restored_strengths = gradient.norm(dim=1), restored_gradient.norm(dim=1)
            if profile == "clean":
                auc = ap = torch.full((len(indices),), torch.nan, device=device)
            else:
                auc, ap = pixel_ranking(residual, mask, field)
            measures = {
                "field_pixels": field.sum(dim=(-2, -1)), "anomaly_pixels": affected.sum(dim=(-2, -1)),
                "rgb_mae": _mean(error, valid), "rgb_ssim": 1 - _mean(dssim, valid),
                "anomaly_input_mae": _mean(initial, affected), "anomaly_restored_mae": _mean(error, affected),
                "unaffected_input_mae": _mean(initial, unaffected), "unaffected_restored_mae": _mean(error, unaffected),
                "unaffected_window_ssim": 1 - _mean(dssim, windows), "pixel_roc_auc": auc, "pixel_ap": ap,
            }
            arrays = torch.stack(tuple(measures.values()), dim=1).cpu().numpy()
            for row, (index, name) in enumerate(zip(indices, names)):
                edge_ratio, edge_cosine = _edge_stats(gradient[row], restored_gradient[row], strengths[row], windows[row])
                scores.append({"profile": profile, "image": name, "patient_id": str(cache.frame.iloc[index].patient_id),
                               **dict(zip(measures, arrays[row])), "strong_edge_ratio": edge_ratio,
                               "strong_edge_cosine": edge_cosine})
                entry = boxes.get(name)
                if entry is None:
                    continue
                for part in ROI_TYPES:
                    l, t, r, b = entry[part]
                    box = np.s_[t:b, l:r]
                    roi = unaffected[row][box]
                    local_windows = windows[row][box]
                    ratio, alignment = _edge_stats(gradient[row, :, t:b, l:r], restored_gradient[row, :, t:b, l:r],
                                                   strengths[row][box], local_windows)
                    mae = _mean(error[row][box], roi).item()
                    ssim = 1 - _mean(dssim[row][box], local_windows).item()
                    anatomy.append({"profile": profile, "image": name, "roi": part, "pixels": int(roi.sum()),
                                    "mae": mae, "ssim": ssim, "strong_edge_ratio": ratio,
                                    "strong_edge_cosine": alignment})
                if entry["panel"]:
                    path = output / "examples" / profile / name
                    path.mkdir(parents=True, exist_ok=False)
                    Image.fromarray(_rgb8(prediction[row])).save(path / "reconstruction_rgb.png")
                    grad_error = (restored_gradient[row] - gradient[row]).norm(dim=0)
                    native_maps = torch.stack((residual[row], error[row], strengths[row], restored_strengths[row],
                                               grad_error)).cpu().numpy()
                    np.savez(path / "maps.npz", **dict(zip(MAPS, native_maps)))
    pd.DataFrame(scores).to_csv(output / "eye_metrics.csv", index=False)
    pd.DataFrame(anatomy).to_csv(output / "anatomy_metrics.csv", index=False)


def _colored(values, field, top):
    image = cv2.applyColorMap(np.rint(np.clip(values / top, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    image[~field] = 0
    return Image.fromarray(image[:, :, ::-1])


def build_panel(path, reference, examples, box, title):
    clean = Image.open(reference / "original_rgb.png").convert("RGB")
    observed = Image.open(reference / "observed_rgb.png").convert("RGB")
    field = np.asarray(Image.open(reference / "field.png")) > 0
    mask = np.asarray(Image.open(reference / "mask.png")) > 0
    support = np.asarray(observed).copy()
    rim = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool) & ~mask
    support[rim] = (0, 230, 255)
    with np.load(examples[0][1] / "maps.npz") as maps:
        gradient = _colored(maps["target_gradient"], field, GRADIENT_MAX)

    def anatomy_tiles(image):
        tiles = []
        for roi in ROI_TYPES:
            tiles.append(image.crop(tuple(box[roi])))
        return tiles

    rows = [("Input and healthy reference", [clean, observed, Image.fromarray(support), gradient, *anatomy_tiles(clean)])]
    for label, folder in examples:
        restored = Image.open(folder / "reconstruction_rgb.png").convert("RGB")
        with np.load(folder / "maps.npz") as maps:
            heat = [_colored(maps[key], field, bound) for key, bound in
                    (("observed_residual", RESIDUAL_MAX), ("healthy_target_error", RESIDUAL_MAX),
                     ("restoration_gradient", GRADIENT_MAX))]
        rows.append((label, [restored, *heat, *anatomy_tiles(restored)]))

    labels = [("Clean RGB", "Observed RGB", "Exact mask outline", "Target gradient", "Optic-disc ROI", "Vessel ROI"),
              ("Restored RGB", "Input residual", "Healthy target error", "Restored gradient", "Optic-disc ROI", "Vessel ROI")]
    size, row_header, label_height, gap, mast = 187, 24, 24, 7, 52
    canvas = Image.new("RGB", (6 * (size + gap) + gap, mast + len(rows) * (size + row_header + label_height + gap)), "#f4f4f1")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 7), title, font=ImageFont.load_default(size=16), fill="#142a28")
    draw.text((gap, 31), f"Fixed map scales   RGB residual and error 0 to {RESIDUAL_MAX:.2f}   luminance gradient 0 to {GRADIENT_MAX}",
              font=ImageFont.load_default(size=12), fill="#253b38")
    for row, (label, images) in enumerate(rows):
        y = mast + row * (size + row_header + label_height + gap)
        draw.text((gap, y + 4), label, font=ImageFont.load_default(size=15), fill="#142a28")
        for column, image in enumerate(images):
            x = gap + column * (size + gap)
            draw.text((x, y + row_header + 3), labels[int(row > 0)][column], font=ImageFont.load_default(size=12), fill="black")
            # Keep the same crop and aspect ratio at every stage and across all models.
            image.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas.paste(image, (x + (size - image.width) // 2, y + row_header + label_height + (size - image.height) // 2))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
