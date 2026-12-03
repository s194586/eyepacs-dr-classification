"""Checks and fidelity measurements for the bounded retinal restoration diagnostic."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage
from torch.nn import functional as F

from src.retinal_restoration_model import (
    balanced_region_mean, region_mean, restoration_loss, squared_error, ssim_discrepancy,
)


def tensor_digest(tensors) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        values = tensor.detach().cpu().contiguous().numpy()
        digest.update(str((values.shape, values.dtype)).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def verify_pair_batch(batch, expected_split: str, *, modified: bool) -> list[dict]:
    original, observed, field, mask = (batch[key] for key in ("original", "observed", "field", "mask"))
    if set(batch["split"]) != {expected_split} or batch["level"].ne(0).any():
        raise ValueError("Diagnostic images must be DR0 on the specified train or validation split")
    for rgb in (original, observed):
        assert rgb.shape[1:] == (3, 512, 512) and rgb.dtype == torch.float32
        assert rgb.min() >= 0 and rgb.max() <= 1 and torch.isfinite(rgb).all()
        values = rgb * 255
        assert (values - values.round()).abs().max() < 1e-4
    assert field.dtype == mask.dtype == torch.bool
    assert field.shape == mask.shape == (len(original), 512, 512)
    assert torch.equal((observed != original).any(dim=1), mask)
    assert not (mask & ~field).any()
    valid_pixels = field.sum(dim=(-2, -1))
    changed_pixels = mask.sum(dim=(-2, -1))
    assert (valid_pixels > changed_pixels).all()
    assert bool(changed_pixels.gt(0).all()) if modified else bool(changed_pixels.eq(0).all())
    return [{"image": image, "patient_id": batch["patient_id"][index], "split": expected_split, "level": 0,
             "fov_pixels": int(valid_pixels[index]), "anomaly_pixels": int(changed_pixels[index]),
             "anomaly_fraction": float(changed_pixels[index] / valid_pixels[index]),
             "rgb_mask_sha256": tensor_digest((original[index], observed[index], mask[index]))}
            for index, image in enumerate(batch["image"])]


def _ssim_reference(x, y):
    """Independent float64 reference with one nonseparable Gaussian convolution."""
    offsets = np.arange(-5, 6, dtype=np.float64)
    yy, xx = np.meshgrid(offsets, offsets)
    window = np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
    window = torch.from_numpy(window / window.sum()).reshape(1, 1, 11, 11).repeat(3, 1, 1, 1)
    x, y = x.double(), y.double()

    def blur(tensor):
        return F.conv2d(tensor, window, padding=5, groups=3)

    mx, my = blur(x), blur(y)
    var_x, var_y = blur(x.square()) - mx.square(), blur(y.square()) - my.square()
    cov = blur(x * y) - mx * my
    numerator = (2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)
    denominator = (mx.square() + my.square() + 0.01**2) * (var_x + var_y + 0.03**2)
    return 1 - (numerator / denominator).clamp(-1, 1).mean(dim=1)


def audit_ssim(device) -> dict:
    generator = torch.Generator().manual_seed(701)
    rng = torch.rand((2, 3, 31, 43), generator=generator)
    first = torch.stack((rng[0], 0.48 + 0.002 * rng[1]))
    second = first.clone()
    second[:, :, 9:22, 10:32] *= 0.88
    reference = _ssim_reference(first, second)
    comparisons = {}
    for name, where in (("cpu", "cpu"), ("cuda", device)):
        x, y = first.to(where), second.to(where).detach().requires_grad_(True)
        discrepancy = ssim_discrepancy(x, y)
        delta = (discrepancy.detach().cpu() - reference).abs().max().item()
        identity = ssim_discrepancy(x, x).abs().max().item()
        discrepancy.mean().backward()
        assert discrepancy.dtype == torch.float32 and torch.isfinite(y.grad).all()
        assert delta < 2e-4 and identity < 2e-4 and y.grad.abs().max() > 0
        comparisons[name] = {"max_abs_error_vs_fp64_2d": delta, "identity_max_abs": identity,
                             "finite_nonzero_gradient": True}
    comparisons["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    return comparisons


def audit_coupling(model, batch) -> dict:
    """Measure the actual forward/backward signal from each production objective."""
    observed, target, field, mask = (batch[key] for key in ("observed", "original", "field", "mask"))
    seen = []
    handle = model.encoder[0][0].register_forward_pre_hook(lambda _layer, inputs: seen.append(inputs[0]))
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = model(observed)
    finally:
        handle.remove()
    assert len(seen) == 1 and seen[0] is observed and predicted.shape == target.shape
    assert predicted.min() >= 0 and predicted.max() <= 1
    mse = squared_error(predicted, target)
    discrepancy = ssim_discrepancy(predicted, target)
    grad_targets = (predicted, model.encoder[0][0].weight, model.encoder[-1][0].weight,
                    model.decoder[-1][3].weight, model.rgb_head.weight)
    metrics = {"actual_input_channels": seen[0].shape[1], "model_output_dtype": str(predicted.dtype),
               "model_output_min": predicted.min().item(), "model_output_max": predicted.max().item()}
    for name, reducer, balanced in (
        ("default", lambda value: region_mean(value, field).mean(), False),
        ("region_weighted", lambda value: balanced_region_mean(value, mask, field).mean(), True),
    ):
        loss = restoration_loss(predicted, target, mask, field, region_balanced=balanced)
        mse_term, ssim_term = reducer(mse).item(), reducer(discrepancy).item()
        assert abs(loss.item() - (mse_term + ssim_term)) < 1e-6
        gradients = torch.autograd.grad(loss, grad_targets, retain_graph=True)
        assert all(torch.isfinite(grad).all() and grad.abs().max() > 0 for grad in gradients)
        output_gradient = gradients[0].float().abs().mean(dim=1)
        metrics[name] = {"mse_term": mse_term, "ssim_term": ssim_term,
                         "affected_output_grad_abs_mean": output_gradient[mask].mean().item(),
                         "unaffected_output_grad_abs_mean": output_gradient[field & ~mask].mean().item(),
                         "parameter_grad_l2": {part: grad.norm().item() for part, grad in
                                                zip(("first_encoder", "bottleneck", "last_decoder", "rgb_head"), gradients[1:])}}
    # SSIM windows centered in the affected mask still differentiate through neighboring pixels.
    masked_ssim = region_mean(discrepancy, mask).mean()
    spread = torch.autograd.grad(masked_ssim, predicted)[0].float().abs().mean(dim=1)
    metrics["affected_window_ssim_gradient_outside_mask_pixels"] = int((spread[field & ~mask] > 0).sum())
    assert metrics["affected_window_ssim_gradient_outside_mask_pixels"] > 0
    return metrics


def _grayscale_gradient(rgb):
    weights = rgb.new_tensor([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1)
    gray = (rgb * weights).sum(dim=1)
    dx = F.pad((gray[..., 2:] - gray[..., :-2]) * 0.5, (1, 1, 0, 0))
    dy = F.pad((gray[:, 2:] - gray[:, :-2]) * 0.5, (0, 0, 1, 1))
    return torch.stack((dx, dy), dim=1)


def _strong_edge_stats(target, prediction, windows):
    true_grad, pred_grad = _grayscale_gradient(target), _grayscale_gradient(prediction)
    true_strength = true_grad.norm(dim=1)
    stats = []
    for truth, estimate, strength, valid in zip(true_grad, pred_grad, true_strength, windows):
        if not valid.any() or strength[valid].amax() == 0:
            stats.append((float("nan"), float("nan")))
            continue
        threshold = torch.quantile(strength[valid], 0.90)
        edges = valid & (strength >= threshold) & (strength > 0)
        a, b = truth[:, edges], estimate[:, edges]
        ratio = b.norm(dim=0).sum() / a.norm(dim=0).sum()
        cosine = (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)
        stats.append((ratio.item(), cosine.item()))
    return np.asarray(stats).T


@torch.inference_mode()
def fidelity_rows(prediction, batch) -> list[dict]:
    target, observed, field, mask = (batch[key] for key in ("original", "observed", "field", "mask"))
    predicted = prediction.float()
    if not torch.isfinite(predicted).all():
        raise FloatingPointError("Non-finite reconstruction")
    affected, unaffected = field & mask, field & ~mask
    windows = F.avg_pool2d(unaffected.float()[:, None], 11, stride=1, padding=5)[:, 0].eq(1)
    discrepancy = ssim_discrepancy(predicted, target)
    values = {}
    for label, image in (("input", observed), ("restored", predicted)):
        error = (image - target).abs()
        for name, region in (("anomaly", affected), ("unaffected", unaffected)):
            present = region.any(dim=(-2, -1))
            mae = region_mean(error.mean(dim=1), region)
            rmse = region_mean(error.square().mean(dim=1), region).sqrt()
            values[f"{name}_{label}_mae"] = mae.masked_fill(~present, torch.nan)
            values[f"{name}_{label}_rmse"] = rmse.masked_fill(~present, torch.nan)
    mse = squared_error(predicted, target)
    values["fov_restored_mae"] = region_mean((predicted - target).abs().mean(dim=1), field)
    values["unaffected_restored_ssim"] = (1 - region_mean(discrepancy, windows)).masked_fill(
        ~windows.any(dim=(-2, -1)), torch.nan)
    values["default_mse"] = region_mean(mse, field)
    values["default_ssim_loss"] = region_mean(discrepancy, field)
    values["weighted_mse"] = balanced_region_mean(mse, mask, field)
    values["weighted_ssim_loss"] = balanced_region_mean(discrepancy, mask, field)
    values["anomaly_mae_fraction_removed"] = 1 - values["anomaly_restored_mae"] / values["anomaly_input_mae"]
    values["anomaly_rmse_fraction_removed"] = 1 - values["anomaly_restored_rmse"] / values["anomaly_input_rmse"]
    arrays = {key: tensor.cpu().numpy() for key, tensor in values.items()}
    arrays["unaffected_strong_edge_ratio"], arrays["unaffected_strong_edge_cosine"] = _strong_edge_stats(
        target, predicted, windows)
    return [{"image": image, **{key: float(array[index]) for key, array in arrays.items()}}
            for index, image in enumerate(batch["image"])]


def save_progression(path: Path, example: dict, objectives: dict, *, detail: bool) -> None:
    """Show the same fixed original, observed input, alteration and steps for both objectives."""
    original = example["original"]
    observed = example["observed"]
    mask = example["mask"]
    outline = ndimage.binary_dilation(mask, iterations=2) & ~mask
    outline_image = observed.copy()
    outline_image[outline] = (0, 220, 255)
    crop = (0, 0, original.shape[1], original.shape[0])
    if detail:
        labels, _ = ndimage.label(mask)
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        y, x = np.argwhere(labels == counts.argmax()).mean(axis=0)
        extent = 128
        left = int(np.clip(round(x) - extent // 2, 0, original.shape[1] - extent))
        top = int(np.clip(round(y) - extent // 2, 0, original.shape[0] - extent))
        crop = left, top, left + extent, top + extent

    rows = [("Healthy target and fixed corrupted observation", [("Clean RGB", original), ("Corrupted RGB", observed),
              ("Exact alteration outline", outline_image)])]
    for label, snapshots in objectives.items():
        rows.append((label, [(f"Step {step}", image) for step, image in snapshots.items()]))
    tile, heading, caption, gap = 238, 24, 22, 7
    canvas = Image.new("RGB", (5 * (tile + gap) + gap, heading + len(rows) * (heading + caption + tile + gap)), "#f8f8f6")
    draw = ImageDraw.Draw(canvas)
    title = f"{example['cohort']}  |  {example['image']}  |  {'128 px detail around largest alteration' if detail else '512 px frame'}"
    draw.text((gap, 6), title, fill="#21332b")
    y = heading
    for name, cells in rows:
        draw.text((gap, y + 4), name, fill="#21332b")
        for index, (label, array) in enumerate(cells):
            x = gap + index * (tile + gap)
            draw.text((x, y + heading + 3), label, fill="black")
            image = Image.fromarray(array).crop(crop)
            image = ImageOps.contain(image, (tile, tile), method=Image.Resampling.LANCZOS)
            canvas.paste(image, (x, y + heading + caption))
        y += heading + caption + tile + gap
    canvas.save(path)
