"""Restoration fidelity, synthetic localization, and validation-only DR scoring."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from src.anomaly_detection import calculate_ranking_metrics
from src.anomaly_scoring import calculate_all_anomaly_scores, calculate_pixel_residuals
from src.frozen_v2_evaluation import METADATA, paired_summary, read_reference_scores, score_summary
from src.inpainting_experiment import PROJECT_ROOT, write_json
from src.retinal_restoration_model import (
    balanced_region_mean, fidelity_region, region_mean, squared_error, ssim_discrepancy,
)


PRIMARY_SCORE = "top_1pct_pixel_l1"
HISTORICAL_VALIDATION = {
    "v1_top5pct": ("autoencoder_scoring/ae256_long_seed42/per_image_scores.csv", "top_5pct_pixel_l1"),
    "v2_top5pct": ("autoencoder_v2/full_512_seed42_01/validation_quick_20261123T215223_240775Z/scores.csv", "top5pct"),
    "patchcore_top5pct": ("pretrained_patch_anomaly/full_patchcore_random_20261125T020112_684100Z/scores.csv",
                          "local_knn_top5pct_mean"),
}


def _to_device(tensor, device):
    return tensor.to(device, non_blocking=device.type == "cuda")


def reconstruct(model, batch, device, amp):
    observed = _to_device(batch["observed"], device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        restored = model(observed)
    return observed, restored.float()


@torch.inference_mode()
def selection_mse(model, loader, device, amp, *, synthetic):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        _, restored = reconstruct(model, batch, device, amp)
        error = squared_error(restored, _to_device(batch["original"], device))
        field = fidelity_region(_to_device(batch["field"], device))
        if synthetic:
            per_eye = balanced_region_mean(error, _to_device(batch["mask"], device), field)
        else:
            per_eye = region_mean(error, field)
        total += per_eye.sum().item()
        count += len(per_eye)
    return total / count


def _rgb8(tensor):
    values = tensor.permute(1, 2, 0).cpu().numpy()
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def _heatmap(values, field, high):
    scaled = np.rint(np.clip(values / high, 0, 1) * 255).astype(np.uint8)
    mapped = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)[..., ::-1].copy()
    mapped[~field] = 0
    return Image.fromarray(mapped)


def _panel(path, title, tiles):
    tile_size, label_height, title_height = 220, 24, 27
    columns = 4
    canvas = Image.new("RGB", (columns * tile_size, title_height + (tile_size + label_height) * 2), "#f4f4f4")
    labels = ImageDraw.Draw(canvas)
    labels.text((7, 7), title, fill="black")
    for index, (label, tile) in enumerate(tiles):
        row, col = divmod(index, columns)
        x = col * tile_size
        y = title_height + row * (tile_size + label_height)
        labels.text((x + 7, y + 5), label, fill="black")
        tile = tile.resize((tile_size, tile_size), Image.Resampling.NEAREST)
        canvas.paste(tile, (x, y + label_height))
    canvas.save(path)


def save_example(directory, row, batch, index, restored, absolute, discrepancy, *, synthetic):
    path = directory / row["image"]
    path.mkdir(parents=True, exist_ok=False)
    field = batch["field"][index].numpy()
    original = Image.fromarray(_rgb8(batch["original"][index]))
    observed = Image.fromarray(_rgb8(batch["observed"][index]))
    reconstruction = Image.fromarray(_rgb8(restored[index]))
    fov = Image.fromarray(field.astype(np.uint8) * 255)
    original.save(path / "original_rgb.png")
    reconstruction.save(path / "reconstruction_rgb.png")
    fov.save(path / "retinal_field.png")
    maps = {"absolute_residual": absolute[index], "ssim_discrepancy": discrepancy[index]}
    absolute_tile = _heatmap(maps["absolute_residual"], field, 0.25)
    ssim_tile = _heatmap(maps["ssim_discrepancy"], field, 1)
    absolute_tile.save(path / "absolute_residual.png")
    ssim_tile.save(path / "ssim_discrepancy.png")
    tiles = [("Original RGB", original), ("Reconstruction RGB", reconstruction),
             ("Abs. residual [0, .25]", absolute_tile), ("SSIM discrepancy [0, 1]", ssim_tile), ("FOV", fov)]
    title = f"{row['image']}  |  DR{row['level']} validation"
    if synthetic:
        mask = batch["mask"][index].numpy()
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
        observed.save(path / "observed_rgb.png")
        mask_image.save(path / "synthetic_mask.png")
        maps["synthetic_mask"] = mask
        outlined = np.array(observed)
        rim = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~mask
        outlined[rim] = (0, 230, 255)
        tiles = [("Original RGB", original), ("Observed RGB", observed), ("Reconstruction RGB", reconstruction),
                 ("Exact synthetic mask", mask_image), *tiles[2:], ("Synthetic mask outline", Image.fromarray(outlined))]
        title = f"{row['image']}  |  Procedural sample  |  {row['family']}  |  {row['profile']}"
    np.savez_compressed(path / "maps.npz", field=field, **maps)
    _panel(path / "panel.png", title, tiles)
    write_json(path / "example.json", row)


def _eye_metadata(batch, index):
    level = int(batch["level"][index])
    return {"image": batch["image"][index], "patient_id": batch["patient_id"][index],
            "split": batch["split"][index], "level": level, "binary_label": int(level > 0)}


def _should_save(counts, group, examples_per_group):
    return examples_per_group is None or counts[group] < examples_per_group


def _synthetic_values(observed, restored, batch, device, target_discrepancy):
    target = _to_device(batch["original"], device)
    mask = _to_device(batch["mask"], device)
    field = fidelity_region(_to_device(batch["field"], device))
    unaffected = field & ~mask
    restoration_error = calculate_pixel_residuals(target, restored)
    l2 = squared_error(restored, target)
    mse = region_mean(l2, field)
    before = region_mean(calculate_pixel_residuals(target, observed), mask)
    after = region_mean(restoration_error, mask)
    return {
        "fidelity_mae": region_mean(restoration_error, field),
        "fidelity_mse": mse,
        "fidelity_ssim": 1 - region_mean(target_discrepancy, field),
        "fidelity_psnr_db": -10 * mse.clamp_min(1e-12).log10(),
        "affected_input_mae": before.masked_fill(before == 0, torch.nan),
        "affected_restoration_mae": after.masked_fill(before == 0, torch.nan),
        "affected_mae_fraction_removed": (1 - after / before.clamp_min(1e-12)).masked_fill(before == 0, torch.nan),
        "unaffected_mae": region_mean(restoration_error, unaffected),
        "unaffected_ssim": 1 - region_mean(target_discrepancy, unaffected),
    }


@torch.inference_mode()
def evaluate_synthetic(model, loader, device, amp, profile, directory, examples_per_group):
    """Evaluate per-eye restoration and macro pixel ranking on healthy validation."""
    model.eval()
    rows, saved = [], Counter()
    for batch in loader:
        observed, restored = reconstruct(model, batch, device, amp)
        absolute = calculate_pixel_residuals(observed, restored).cpu().numpy()
        discrepancy = ssim_discrepancy(observed, restored)
        target_discrepancy = discrepancy if profile == "clean" else ssim_discrepancy(
            _to_device(batch["original"], device), restored)
        values = {key: value.cpu().numpy() for key, value in
                  _synthetic_values(observed, restored, batch, device, target_discrepancy).items()}
        discrepancy = discrepancy.cpu().numpy()
        for i, family in enumerate(batch["family"]):
            field, mask = batch["field"][i].numpy(), batch["mask"][i].numpy()
            row = {**_eye_metadata(batch, i), "profile": profile, "family": family,
                   "requested_family": batch["requested_family"][i], "field_pixels": int(field.sum()),
                   "changed_pixels": int(mask.sum()), **{key: value[i] for key, value in values.items()}}
            row.update(pixel_l1_roc_auc=np.nan, pixel_l1_ap=np.nan, pixel_ssim_roc_auc=np.nan, pixel_ssim_ap=np.nan)
            if 0 < row["changed_pixels"] < row["field_pixels"]:
                for name, score_map in (("l1", absolute), ("ssim", discrepancy)):
                    ranking = calculate_ranking_metrics(mask[field], score_map[i][field])
                    row[f"pixel_{name}_roc_auc"] = ranking["roc_auc"]
                    row[f"pixel_{name}_ap"] = ranking["pr_auc"]
            rows.append(row)
            if _should_save(saved, family, examples_per_group):
                save_example(directory, row, batch, i, restored, absolute, discrepancy, synthetic=True)
                saved[family] += 1
    return pd.DataFrame(rows)


def summarize_synthetic(frame):
    metrics = [name for name in frame if name.startswith(("fidelity_", "affected_", "unaffected_", "pixel_"))]

    def summarize(group):
        return {"eyes": len(group), "modified_eyes": int(group.changed_pixels.gt(0).sum()),
                "empty_fov_eyes": int(group.field_pixels.eq(0).sum()),
                "pixel_ranking_eyes": int(group.pixel_l1_roc_auc.notna().sum()),
                **group[metrics].mean().to_dict()}

    return {profile: {"overall": summarize(group), "by_family": {
        family: summarize(part) for family, part in group.groupby("requested_family")
    }} for profile, group in frame.groupby("profile")}


@torch.inference_mode()
def evaluate_real(model, loader, device, amp, directory, examples_per_group):
    """Score original validation inputs with a single RGB reconstruction per eye."""
    model.eval()
    rows, saved = [], Counter()
    for batch in loader:
        observed, restored = reconstruct(model, batch, device, amp)
        field = _to_device(batch["field"], device)
        absolute = calculate_pixel_residuals(observed, restored)
        discrepancy = ssim_discrepancy(observed, restored)
        absolute_scores, _ = calculate_all_anomaly_scores(absolute, field)
        ssim_scores, _ = calculate_all_anomaly_scores(discrepancy, field)
        field_pixels = field.sum(dim=(-2, -1)).cpu().numpy()
        scores = {**absolute_scores, **{
            f"ssim_{name.removesuffix('_l1')}": score for name, score in ssim_scores.items()
        }}
        scores = {key: score.cpu().numpy() for key, score in scores.items()}
        for i in range(len(restored)):
            row = {**_eye_metadata(batch, i), "field_pixels": int(field_pixels[i]),
                   **{name: values[i] if field_pixels[i] else 0.0 for name, values in scores.items()}}
            rows.append(row)
            if _should_save(saved, row["level"], examples_per_group):
                save_example(directory, row, batch, i, restored, absolute.cpu().numpy(),
                             discrepancy.cpu().numpy(), synthetic=False)
                saved[row["level"]] += 1
    return pd.DataFrame(rows), tuple(scores)


def attach_history(frame, validation):
    for name, (relative, column) in HISTORICAL_VALIDATION.items():
        archived = PROJECT_ROOT / "results" / relative
        reference = read_reference_scores(archived, validation[METADATA], frame, [column])
        frame[name] = reference[column].to_numpy()


def real_endpoints(frame, scores, draws, seed, *, history=()):
    endpoints = {}
    for name, part in (("dr0_vs_dr1_to_4", frame), ("dr0_vs_dr2_to_4", frame.loc[frame.level.ne(1)])):
        endpoints[name] = {
            "eyes": len(part), "patients": part.patient_id.nunique(),
            "empty_fov_eyes": int(part.field_pixels.eq(0).sum()),
            "scores": {score: score_summary(part, score, draws if score == PRIMARY_SCORE else 0, seed)
                       for score in scores},
            "paired_patient_bootstrap": {ref: paired_summary(part, ref, PRIMARY_SCORE, draws, seed)
                                         for ref in history},
        }
    return endpoints
