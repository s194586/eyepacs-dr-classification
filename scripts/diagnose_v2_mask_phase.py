"""Run the fixed eight-eye CUDA diagnostic of V2 mask-grid phase."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.frozen_v2_evaluation import METADATA, create_output, load_context, metadata_row
from src.frozen_v2_residuals import distance_inside_fov
from src.inpainting_anomaly import inference_masks, masked_reconstruction
from src.inpainting_dataset import masked_input
from src.inpainting_experiment import make_loader, project_path, sha256_file, write_json


CHECKPOINT = Path("results/autoencoder_v2/full_512_seed42_01/best_model.pt")
CHECKPOINT_SHA256 = "c8aa9595a1b59fa0caef3c7fb3ad3da21e066e5af6277df542e2adecd36d26fc"
PRIOR_MANIFEST = Path(
    "results/autoencoder_v2/frozen_followup/smoke_20261124_9b21098a/patterns/validation_used.csv"
)
OFFSETS = ((0, 0), (8, 8), (16, 16), (24, 24), (1, 1), (4, 4), (2, 6))
ASSIGNMENT_SEEDS = (42, 43, 44, 45)
LEGACY_OFFSETS = ((0, 0), (2, 6), (23, 12), (19, 26))
PATCH_SIZE = 32
STRIDE = 8
GROUPS = 4
INTERIOR_MARGIN = 64
PATTERN_BATCH_SIZE = 2
USE_AMP = True
RESIDUAL_VMAX = .4


def load_same_eight(labels):
    path = project_path(PRIOR_MANIFEST)
    used = pd.read_csv(path, dtype={"image": str, "patient_id": str})[METADATA]
    if len(used) != 8 or not used.image.is_unique or not used.split.eq("val").all():
        raise ValueError("Expected the original eight unique validation images")
    expected = labels.loc[labels.split.eq("val"), METADATA].set_index("image")
    if not np.array_equal(used.set_index("image").to_numpy(), expected.loc[used.image].to_numpy()):
        raise ValueError("The eight-eye manifest metadata does not match the checkpoint split")
    return used


def assignment_template(seed, side):
    """Fix a shared tile assignment and add a balanced row/column for partial tiles."""
    rng = torch.Generator().manual_seed(seed)
    core = torch.empty(side*side, dtype=torch.long)
    core[torch.randperm(core.numel(), generator=rng)] = torch.arange(core.numel()) % GROUPS
    template = torch.full((side+1, side+1), -1, dtype=torch.long)
    template[:side, :side] = core.reshape(side, side)
    fringe = template == -1
    template[fringe] = torch.randperm(int(fringe.sum()), generator=rng) % GROUPS
    return template


def translated_layout(template, offset, size):
    """Use the legacy positive-offset convention with fixed (tile row, tile col) labels."""
    y, x = [(torch.arange(size) + shift)//PATCH_SIZE for shift in offset]
    return template[y[:, None], x[None, :]]


def check_legacy_layout(size):
    """Recover offsets directly from legacy masks and check the independent baseline layout."""
    field = torch.ones(1, 1, size, size, dtype=torch.bool)
    legacy = torch.cat(list(inference_masks(field, PATCH_SIZE, 16, GROUPS, ASSIGNMENT_SEEDS[0])))
    cycles = legacy[:, 0].reshape(4, GROUPS, size, size)
    if not cycles.sum(dim=1).eq(1).all():
        raise RuntimeError("Legacy mask cycle does not partition the frame exactly once")
    offsets = []
    for cycle in cycles:
        layout = cycle.int().argmax(dim=0)
        detected = []
        for grid in (layout, layout.T):
            edges = torch.where((grid[1:] != grid[:-1]).any(dim=1))[0] + 1
            phases = torch.unique((-edges) % PATCH_SIZE)
            if phases.numel() != 1:
                raise RuntimeError("Legacy group transitions cross unexpected grid lines")
            detected.append(int(phases.item()))
        offsets.append(tuple(detected))
    if tuple(offsets) != LEGACY_OFFSETS:
        raise RuntimeError(f"Unexpected legacy grid offsets {offsets}")
    template = assignment_template(ASSIGNMENT_SEEDS[0], size//PATCH_SIZE)
    initial = translated_layout(template, LEGACY_OFFSETS[0], size)
    if not torch.equal(initial, cycles[0].int().argmax(dim=0)):
        raise RuntimeError("The controlled (0, 0) layout does not reproduce original inference")
    return legacy, offsets


@torch.inference_mode()
def measure_cycle(model, image, masks):
    predictions = []
    for hidden in masks.split(PATTERN_BATCH_SIZE):
        inputs = masked_input(image.expand(len(hidden), -1, -1, -1), hidden)
        with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
            predictions.append(model(inputs).float())
    predicted = torch.cat(predictions)
    if not torch.isfinite(predicted).all():
        raise RuntimeError("Found a nonfinite prediction")
    errors = (predicted-image).abs().mean(dim=1, keepdim=True)
    residual = torch.where(masks, errors, 0).sum(dim=0)[0]
    mosaic = torch.where(masks, predicted, 0).sum(dim=0)
    return errors, residual, mosaic


def save_overview(path, original, interior, examples):
    """Rows of reconstruction mosaics and residual maps on shared scales."""
    size, heading = 256, 36
    columns = len(examples)+1
    figure = np.full((2*size+heading, columns*size, 3), 255, dtype=np.uint8)

    def put(index, top, bottom, title):
        region = slice(index*size, (index+1)*size)
        for y, image in ((heading, top), (heading+size, bottom)):
            figure[y:y+size, region] = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        cv2.putText(figure, title, (index*size+7, 24), cv2.FONT_HERSHEY_SIMPLEX, .44, (20, 20, 20), 1)

    def rgb(image):
        return cv2.cvtColor(np.round(np.clip(image, 0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    interior_panel = np.repeat((interior*255).astype(np.uint8)[..., None], 3, axis=-1)
    put(0, rgb(original), interior_panel, "Original / common interior")
    for index, (offset, mosaic, residual, full_l1, interior_l1) in enumerate(examples, start=1):
        scaled = np.nan_to_num(np.clip(residual/RESIDUAL_VMAX, 0, 1))
        heat = cv2.applyColorMap(np.round(scaled*255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        heat[~np.isfinite(residual)] = (128, 128, 128)
        title = f"{offset}  L1 {full_l1:.4f} / {interior_l1:.4f}"
        put(index, rgb(mosaic), heat, title)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), figure):
        raise OSError(f"Could not write {path}")


def check_legacy_for_image(model, image, valid, legacy, residual, mosaic):
    masks = torch.cat(list(inference_masks(valid[None, None], PATCH_SIZE, 16, GROUPS, ASSIGNMENT_SEEDS[0])))
    if not torch.equal(masks, legacy & valid):
        raise RuntimeError("Legacy masks do not equal the audited group layouts restricted to the FOV")
    baseline = masked_reconstruction(
        model, image, valid[None, None], patch_size=PATCH_SIZE, patterns=GROUPS,
        pattern_batch_size=PATTERN_BATCH_SIZE, seed=ASSIGNMENT_SEEDS[0], use_amp=USE_AMP,
    )
    expected_residual = baseline["anomaly_map"][0, 0, valid]
    expected_mosaic = baseline["reconstruction"][0][:, valid]
    if not (torch.allclose(expected_residual, residual[valid], atol=1e-7, rtol=0)
            and torch.allclose(expected_mosaic, mosaic[:, valid], atol=1e-7, rtol=0)):
        raise RuntimeError("Diagnostic baseline does not match the legacy four-pattern inference output")
    return float((expected_residual-residual[valid]).abs().max())


def masks_for(layout, valid):
    return (layout == torch.arange(GROUPS, device=valid.device)[:, None, None, None]) & valid


def collect(model, used, device, config, output, size, legacy):
    layouts = {}
    for seed in ASSIGNMENT_SEEDS:
        template = assignment_template(seed, size//PATCH_SIZE)
        for offset in OFFSETS:
            layouts[seed, offset] = translated_layout(template, offset, size)[None, None].to(device)
    legacy = legacy.to(device)
    selected_examples = {used.image.iloc[0], used.loc[used.level.idxmax(), "image"]}
    cycle_rows, pattern_rows, legacy_deltas = [], [], []
    for batch in make_loader(used, config, batch_size=1):
        metadata = metadata_row(batch, 0)
        image = batch["image"].to(device)
        field_cpu = batch["valid_mask"][0, 0].numpy()
        valid = batch["valid_mask"][0, 0].to(device)
        interior_cpu = distance_inside_fov(field_cpu) > INTERIOR_MARGIN
        interior = torch.from_numpy(interior_cpu).to(device)
        region_sizes = torch.stack((valid.sum(), interior.sum()))
        if not interior_cpu.any():
            raise RuntimeError(f"No common interior pixels for {metadata['image']}")
        figures = []
        for (seed, offset), layout in layouts.items():
            masks = masks_for(layout, valid)
            coverage = masks[:, 0].sum(dim=0)
            if not torch.equal(coverage, valid.long()):
                raise RuntimeError("A controlled cycle does not cover the FOV exactly once")
            errors, residual, mosaic = measure_cycle(model, image, masks)
            hidden_pixels = torch.stack((masks.sum(dim=(1, 2, 3)),
                                         (masks & interior).sum(dim=(1, 2, 3))), dim=1)
            fractions = (hidden_pixels/region_sizes).cpu().numpy()
            pattern_errors = torch.where(masks, errors, 0)
            sums = torch.stack((pattern_errors.sum(dim=(1, 2, 3)),
                                (pattern_errors*interior).sum(dim=(1, 2, 3))), dim=1)
            cycle_l1 = (sums.sum(dim=0)/region_sizes).cpu().numpy()
            pattern_l1 = torch.where(hidden_pixels > 0, sums/hidden_pixels, torch.nan).cpu().numpy()
            row = {**metadata, "assignment_seed": seed, "offset_y": offset[0], "offset_x": offset[1],
                   "phase_y": offset[0] % STRIDE, "phase_x": offset[1] % STRIDE}
            cycle_rows.append({
                **row, "l1_fov": cycle_l1[0], "l1_interior": cycle_l1[1],
                "fov_pixels": int(region_sizes[0]), "interior_pixels": int(region_sizes[1]),
                "interior_fov_fraction": float(region_sizes[1]/region_sizes[0]),
                "coverage_fraction": 1.0, "interior_coverage_fraction": 1.0,
                "coverage_min_fov": 1, "coverage_max_fov": 1,
                "pattern_fov_fraction_min": float(fractions[:, 0].min()),
                "pattern_fov_fraction_max": float(fractions[:, 0].max()),
                "pattern_interior_fraction_min": float(fractions[:, 1].min()),
                "pattern_interior_fraction_max": float(fractions[:, 1].max()),
            })
            pattern_rows.extend({
                **row, "pattern": i+1, "hidden_fov_fraction": fractions[i, 0],
                "hidden_interior_fraction": fractions[i, 1], "hidden_fov_pixels": int(hidden_pixels[i, 0]),
                "hidden_interior_pixels": int(hidden_pixels[i, 1]),
                "l1_fov": pattern_l1[i, 0], "l1_interior": pattern_l1[i, 1],
            } for i in range(GROUPS))
            if seed == ASSIGNMENT_SEEDS[0] and offset == (0, 0):
                legacy_deltas.append(check_legacy_for_image(model, image, valid, legacy, residual, mosaic))
            if seed == ASSIGNMENT_SEEDS[0] and metadata["image"] in selected_examples:
                figures.append((offset, mosaic.permute(1, 2, 0).cpu().numpy(),
                                residual.masked_fill(~valid, torch.nan).cpu().numpy(), *cycle_l1))
        if figures:
            original = batch["image"][0].permute(1, 2, 0).numpy()
            name = metadata["image"]
            save_overview(output/"examples"/f"{name}.png", original, interior_cpu, figures)
            np.savez_compressed(output/"examples"/f"{name}.npz",
                               offsets=np.array(OFFSETS), fov=field_cpu, interior=interior_cpu,
                               mosaics=np.stack([entry[1] for entry in figures]),
                               residuals=np.stack([entry[2] for entry in figures]))
        print(f"Scored {metadata['image']} on {len(layouts)} independent four-pattern cycles", flush=True)
    return pd.DataFrame(cycle_rows), pd.DataFrame(pattern_rows), max(legacy_deltas)


def save_report(output, cycles, patterns):
    offset_cols = ["offset_y", "offset_x", "phase_y", "phase_x"]
    scores = ["l1_fov", "l1_interior"]
    zero = cycles.loc[cycles.offset_y.eq(0) & cycles.offset_x.eq(0)]
    baseline = zero.set_index(["image", "assignment_seed"])[scores].add_suffix("_at_zero")
    paired = cycles.join(baseline, on=["image", "assignment_seed"], validate="many_to_one")
    for score in scores:
        paired[f"delta_{score}"] = paired[score]-paired[f"{score}_at_zero"]
    per_offset = paired.groupby(offset_cols, sort=False).agg(
        image_cycles=("image", "size"), l1_fov=("l1_fov", "mean"), l1_interior=("l1_interior", "mean"),
        delta_l1_fov=("delta_l1_fov", "mean"), delta_l1_interior=("delta_l1_interior", "mean"),
        min_paired_interior_delta=("delta_l1_interior", "min"),
        max_paired_interior_delta=("delta_l1_interior", "max"),
        min_hidden_fov_fraction=("pattern_fov_fraction_min", "min"),
        max_hidden_fov_fraction=("pattern_fov_fraction_max", "max"),
        min_hidden_interior_fraction=("pattern_interior_fraction_min", "min"),
        max_hidden_interior_fraction=("pattern_interior_fraction_max", "max"),
    )
    per_seed = zero.groupby("assignment_seed")[scores].mean()
    ranges_by_image = zero.groupby("image")[scores].agg(lambda x: x.max()-x.min())
    paired.to_csv(output/"per_image_cycles.csv", index=False)
    patterns.to_csv(output/"per_pattern.csv", index=False)
    per_offset.to_csv(output/"per_offset.csv")
    per_seed.to_csv(output/"zero_offset_by_seed.csv")
    write_json(output/"metrics.json", {
        "images": cycles.image.nunique(), "assignment_seeds": list(ASSIGNMENT_SEEDS),
        "n_image_cycles": len(cycles),
        "interior_fov_fraction": cycles.drop_duplicates("image").interior_fov_fraction.describe().to_dict(),
        "per_offset": per_offset.reset_index().to_dict("records"),
        "zero_offset_seed_means": per_seed.reset_index().to_dict("records"),
        "zero_offset_mean_and_max_within_image_range": {
            score: {"mean": ranges_by_image[score].mean(), "max": ranges_by_image[score].max()}
            for score in scores
        },
    })


def main():
    legacy_sources = ["src/inpainting_anomaly.py", "src/inpainting_dataset.py",
                      "src/inpainting_autoencoder_model.py", "src/autoencoder_model.py"]
    protected = (CHECKPOINT, PRIOR_MANIFEST, *legacy_sources)
    hashes = {str(path): sha256_file(project_path(path)) for path in protected}
    model, labels, device, config, provenance = load_context(CHECKPOINT, "cuda", workers=0)
    if (provenance["checkpoint_sha256"] != CHECKPOINT_SHA256 or provenance["checkpoint_epoch"] != 29
            or (config["image_size"], config["patch_size"], config["seed"]) != (512, PATCH_SIZE, ASSIGNMENT_SEEDS[0])
            or model.downsampling_factor != STRIDE):
        raise ValueError("Expected the original epoch-29, 512-pixel V2 checkpoint")
    used = load_same_eight(labels)
    legacy, offsets = check_legacy_layout(config["image_size"])
    output = create_output("mask_phase")
    used.to_csv(output/"validation_used.csv", index=False)
    write_json(output/"run_config.json", {
        **provenance, "prior_manifest": str(PRIOR_MANIFEST),
        "checkpoint_config": config, "offsets_yx": OFFSETS, "legacy_measured_offsets_yx": offsets,
        "assignment_seeds": ASSIGNMENT_SEEDS, "encoder_stride": STRIDE,
        "interior_margin_px": INTERIOR_MARGIN, "pattern_batch_size": PATTERN_BATCH_SIZE,
        "patterns_per_cycle": GROUPS, "amp": USE_AMP, "residual_vmax": RESIDUAL_VMAX,
        "torch_version": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
    })
    cycles, patterns, max_delta = collect(model, used, device, config, output, config["image_size"], legacy)
    if any(sha256_file(project_path(path)) != digest for path, digest in hashes.items()):
        raise RuntimeError("A protected input changed during the diagnostic")
    save_report(output, cycles, patterns)
    write_json(output/"legacy_checks.json", {
        "observed_offsets_yx": offsets, "legacy_cycle_partition_exact": True,
        "max_abs_pixel_residual_delta_vs_legacy_four_pattern": max_delta,
        "protected_inputs_sha256_before_and_after": hashes, "test_evaluated": False,
    })
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
