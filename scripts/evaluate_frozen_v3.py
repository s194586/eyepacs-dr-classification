"""Fit train-only normalization, check synthetic DR0, then score original validation with frozen V3."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.frozen_v2_evaluation import METADATA, read_reference_scores
from src.frozen_v3_analysis import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, ENDPOINTS, attach_quality, localization, quality_associations,
    quality_subgroups, summarize_synthetic, validation_metrics,
)
from src.frozen_v3_panels import DISPLAY, save_panel
from src.frozen_v3_scoring import (
    PRIMARY_SCORE, SCORES, discrepancy_maps, encode, fit_normalizer, image_scores, map_fields,
    normalizer_tensors, reconstruct_with_features, score_batch, scoring_spec,
)
from src.inpainting_dataset import sample_seed
from src.inpainting_experiment import PROJECT_ROOT, sha256_file, write_json
from src.retinal_restoration_corruption import GENERALIZATION, MATCHED, corrupt_fundus
from src.retinal_restoration_data import (
    CHECKPOINT_VERSION, DEFAULT_IMAGES, DEFAULT_MANIFEST, IMAGE_SIZE, OUTPUT_ROOT, SPLIT_SHA256,
    RestorationDataset, compute_device, load_protocol, make_loader, new_run,
)
from src.retinal_restoration_evaluation import _rgb8, reconstruct
from src.retinal_restoration_model import ModelSpec, RetinalRestorationAutoencoder


CHECKPOINT = (OUTPUT_ROOT / "restoration_perlin_noskip_w32_full_seed42"
              / "best_model_snapshot_20261130_231506.pt")
ARCHIVE = OUTPUT_ROOT / "restoration_w32_full_validation_20261130_231618"
QUALITY_AUDIT = PROJECT_ROOT / "results/quality_audit_20261128_4c28c9"
CODE = ("scripts/evaluate_frozen_v3.py", "src/frozen_v3_scoring.py", "src/frozen_v3_analysis.py",
        "src/frozen_v3_panels.py", "src/retinal_restoration_model.py", "src/retinal_restoration_data.py",
        "src/retinal_restoration_evaluation.py", "src/retinal_restoration_corruption.py",
        "src/anomaly_scoring.py", "src/preprocessing.py", "src/inpainting_dataset.py")
NORMALIZER_EYES, NORMALIZER_SEED = 512, 62001
SYNTHETIC_EYES, SYNTHETIC_SEED = 96, 62002
EXPOSURE_GAINS, SHADE_AMPLITUDE, SHADE_SLOPE = (0.75, 1.25), 0.25, 2.0
LESIONS = {
    "perlin": MATCHED,
    "dark_spots": GENERALIZATION,
    "hemorrhage_like": GENERALIZATION,
    "exudate_like": GENERALIZATION,
}
SHADED_LESION = "shaded_hemorrhage_like"
CONDITIONS = ("clean", "exposure", "shading", *LESIONS, SHADED_LESION)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _panel_eyes(path):
    if path is None:
        return []
    eyes = _read_json(path)["real_panel_eyes"]
    if (not isinstance(eyes, list)
            or any(not isinstance(eye, str) or re.fullmatch(r"\d+_(?:left|right)", eye) is None for eye in eyes)
            or len(eyes) != len(set(eyes))):
        raise ValueError("The private panel protocol must contain a list of distinct EyePACS eye names")
    return eyes


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "validation"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--panel-protocol", type=Path, help="Private archived protocol for the optional real cases")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    return args


def _loader(dataset, workers):
    return make_loader(dataset, batch_size=8, workers=workers, cuda=True)


def _patient_sample(frame, count, seed):
    sample = frame.sample(frac=1, random_state=seed).drop_duplicates("patient_id").head(count)
    if len(sample) != count:
        raise ValueError(f"Unable to sample {count} distinct patients")
    return sample.sort_values("image").reset_index(drop=True)


def _load_model(device):
    archived = _read_json(ARCHIVE / "evaluation.json")
    checkpoint_hash = sha256_file(CHECKPOINT)
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    run = saved["run"]
    spec = ModelSpec("restoration", base_channels=32)
    if (checkpoint_hash != archived["checkpoint_sha256"] or saved["epoch"] != archived["checkpoint_epoch"]
            or saved["version"] != CHECKPOINT_VERSION or saved["alpha"] != 0
            or run["image_size"] != IMAGE_SIZE or run["scope"] != "full"
            or run["split_sha256"] != SPLIT_SHA256 or run["model_spec"] != asdict(spec)
            or run["primary_score"] != PRIMARY_SCORE or archived["batch_size"] != 8 or not archived["amp"]):
        raise ValueError("The checkpoint or evaluation metadata differs from the original frozen V3 run")
    model = RetinalRestorationAutoencoder(spec)
    model.load_state_dict(saved["model_state"], strict=True)
    return model.requires_grad_(False).eval().to(device), saved["epoch"], checkpoint_hash


def _protocol(epoch, checkpoint_hash, device, panel_eyes):
    previous = ARCHIVE / "validation_scores.csv"
    evidence = QUALITY_AUDIT / "evidence"
    return {
        "checkpoint": str(CHECKPOINT.relative_to(PROJECT_ROOT)), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_epoch": epoch, "manifest": str(DEFAULT_MANIFEST.relative_to(PROJECT_ROOT)),
        "split_sha256": SPLIT_SHA256, "original_validation_scores_sha256": sha256_file(previous),
        "quality_manifest_sha256": sha256_file(evidence / "team_manifest.csv"),
        "eyeq_annotations_sha256": sha256_file(evidence / "Label_EyeQ_train.csv"),
        "quality_report_sha256": sha256_file(QUALITY_AUDIT / "REPORT.md"),
        "image_size": IMAGE_SIZE, "batch_size": 8, "torch": torch.__version__, "opencv": cv2.__version__,
        "device": torch.cuda.get_device_name(device), "precision": "CUDA BF16 model, FP32 discrepancies",
        "scoring": scoring_spec(), "normalizer_eyes": NORMALIZER_EYES, "normalizer_seed": NORMALIZER_SEED,
        "synthetic_eyes": SYNTHETIC_EYES, "synthetic_seed": SYNTHETIC_SEED, "conditions": CONDITIONS,
        "synthetic_lesion_profiles": {family: asdict(profile) for family, profile in LESIONS.items()},
        "exposure_gains": EXPOSURE_GAINS, "shade_amplitude": SHADE_AMPLITUDE, "shade_slope": SHADE_SLOPE,
        "endpoints": ENDPOINTS, "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED,
        "real_panel_eyes": panel_eyes, "display": DISPLAY,
        "code_sha256": {file: sha256_file(PROJECT_ROOT / file) for file in CODE},
    }


def _illuminate(rgb, gain):
    return np.rint(np.clip(rgb.astype(np.float32) * gain, 0, 255)).astype(np.uint8)


class SyntheticSuite(Dataset):
    """Generate geometrically matched DR0 counterfactuals from one raw JPEG read."""

    def __init__(self, dataset):
        self.dataset = dataset
        axis = ((np.arange(IMAGE_SIZE, dtype=np.float32) + 0.5) / IMAGE_SIZE) * 2 - 1
        self.x, self.y = axis[None, :], axis[:, None]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        original = _rgb8(item["original"])
        field = item["field"].numpy()
        rng = np.random.default_rng(sample_seed(SYNTHETIC_SEED, item["image"]))
        exposure_gain = float(rng.choice(EXPOSURE_GAINS))
        angle = rng.uniform(0, 2 * np.pi)
        gradient = np.cos(angle) * self.x + np.sin(angle) * self.y
        shading_gain = (1 + SHADE_AMPLITUDE * np.tanh(SHADE_SLOPE * gradient))[..., None]
        shading = _illuminate(original, shading_gain)
        images = {"clean": original, "exposure": _illuminate(original, exposure_gain), "shading": shading}
        masks = {condition: np.zeros_like(field) for condition in images}
        for variant, (name, profile) in enumerate(LESIONS.items(), 1):
            lesion_rng = np.random.default_rng(sample_seed(SYNTHETIC_SEED, item["image"], variant))
            result = corrupt_fundus(original, field, name, lesion_rng, profile)
            images[name], masks[name] = result.corrupted, result.mask
        images[SHADED_LESION] = _illuminate(images["hemorrhage_like"], shading_gain)
        masks[SHADED_LESION] = (images[SHADED_LESION] != shading).any(axis=2)
        for name in (*LESIONS, SHADED_LESION):
            reference = shading if name == SHADED_LESION else original
            if not np.array_equal(masks[name], (images[name] != reference).any(axis=2)) or (masks[name] & ~field).any():
                raise ValueError(f"Corruption mask is inconsistent for {item['image']} / {name}")
        return {
            **item, "exposure_gain": exposure_gain, "shading_angle": angle,
            "images": {name: torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
                       for name, rgb in images.items()},
            "lesion_masks": {name: torch.from_numpy(mask) for name, mask in masks.items()},
        }


def _describe_replay(new, old):
    delta = (new - old).abs()
    return {
        "eyes": len(delta), "mean_absolute_difference": float(delta.mean()),
        "max_absolute_difference": float(delta.max()), "above_1e-6": int(delta.gt(1e-6).sum()),
        "worst_eye": str(delta.idxmax()),
    }


def _assert_replay(new, old):
    if not new.index.equals(old.index) or not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("Baseline replay requires identical eyes and finite scores")
    comparison = _describe_replay(new, old)
    if comparison["above_1e-6"]:
        raise ValueError(f"Original RGB baseline failed replay: {comparison}")
    return comparison


def _synthetic_row(batch, index, condition, control):
    return {
        "image": batch["image"][index], "patient_id": batch["patient_id"][index],
        "condition": condition, "control": control,
        "exposure_gain": float(batch["exposure_gain"][index]), "shading_angle": float(batch["shading_angle"][index]),
        "field_pixels": int(batch["field"][index].sum()),
        "changed_pixels": int(batch["lesion_masks"][condition][index].sum()),
    }


def _attenuation(clean, observed, restored, mask, field):
    before = (clean - observed).abs().mean(dim=0)
    after = (clean - restored).abs().mean(dim=0)
    if not mask.any():
        return {"input_change_fov_mae": float(before[field].mean()),
                "reconstruction_to_control_fov_mae": float(after[field].mean())}
    input_mae = float(before[mask].mean())
    output_mae = float(after[mask].mean())
    return {
        "input_change_fov_mae": float(before[field].mean()), "reconstruction_to_control_fov_mae": float(after[field].mean()),
        "lesion_input_mae": input_mae, "lesion_reconstructed_mae": output_mae,
        "lesion_fraction_removed": 1 - output_mae / input_mae,
    }


@torch.inference_mode()
def _run_synthetic(model, dataset, workers, device, normalizer, out):
    rows, fidelity = [], []
    panel_eyes = [dataset.dataset.rows[index][0] for index in (0, len(dataset) // 2)]
    for batch_number, batch in enumerate(_loader(dataset, workers), 1):
        field = batch["field"].to(device, non_blocking=True)
        valid = map_fields(field)
        valid_cpu = {name: value.cpu().numpy() for name, value in valid.items()}
        encoded_controls = {}
        for condition in CONDITIONS:
            rgb_batch = {"observed": batch["images"][condition]}
            observed, restored, encoded_observed = reconstruct_with_features(model, rgb_batch, device, True)
            encoded_restored = encode(model, restored, True)
            if condition in ("clean", "shading"):
                encoded_controls[condition] = observed, encoded_observed
            if batch_number == 1 and condition == "clean":
                _, normal_forward = reconstruct(model, rgb_batch, device, True)
                torch.testing.assert_close(restored, normal_forward, atol=0, rtol=0)
                for name, features in encode(model, observed, True).items():
                    torch.testing.assert_close(encoded_observed[name], features, atol=0, rtol=0)
                if not torch.isfinite(restored).all() or restored.min() < 0 or restored.max() > 1:
                    raise ValueError("V3 did not return finite RGB in [0,1]")
            maps = discrepancy_maps(observed, restored, encoded_observed, encoded_restored, field, normalizer)
            scores = {name: value.cpu().numpy() for name, value in image_scores(maps, valid).items()}
            maps = {name: value.cpu().numpy() for name, value in maps.items()}
            control = "shading" if condition == SHADED_LESION else "clean"
            is_lesion = condition in LESIONS or condition == SHADED_LESION
            oracle_maps = {}
            if is_lesion:
                # Synthetic-only upper reference: substitute the actual lesion-free RGB.
                base, features = encoded_controls[control]
                oracle_maps = {name: value.cpu().numpy() for name, value in
                               discrepancy_maps(observed, base, encoded_observed, features, field, normalizer).items()}
            restored_cpu = restored.cpu()
            for index, name in enumerate(batch["image"]):
                row = _synthetic_row(batch, index, condition, control)
                mask, fov = batch["lesion_masks"][condition][index], batch["field"][index]
                fidelity.append({**row, **_attenuation(batch["images"][control][index],
                    batch["images"][condition][index], restored_cpu[index], mask, fov)})
                for score in SCORES:
                    pixel_auc = pixel_ap = lesion_mean = background_mean = prevalence = oracle_auc = oracle_ap = np.nan
                    if row["changed_pixels"]:
                        eligible = valid_cpu[score][index]
                        pixel_auc, pixel_ap, lesion_mean, background_mean, prevalence = localization(
                            maps[score][index], eligible, fov.numpy(), mask.numpy())
                        oracle_auc, oracle_ap, *_ = localization(
                            oracle_maps[score][index], eligible, fov.numpy(), mask.numpy())
                    rows.append({
                        **row, "score": score, "image_score": scores[score][index],
                        "pixel_auc": pixel_auc, "pixel_ap": pixel_ap, "pixel_prevalence": prevalence,
                        "lesion_map_mean": lesion_mean, "background_map_mean": background_mean,
                        "oracle_pixel_auc": oracle_auc, "oracle_pixel_ap": oracle_ap,
                    })
                if name in panel_eyes:
                    save_panel(out / "synthetic_panels" / name / condition, f"{name} | DR0 | {condition}",
                               batch["original"][index], batch["images"][condition][index], restored_cpu[index],
                               fov.numpy(), {key: value[index] for key, value in maps.items()},
                               {key: value[index] for key, value in valid_cpu.items()}, mask=mask.numpy())
        print(f"DR0 checks: {len(fidelity) // len(CONDITIONS)}/{len(dataset)} eyes", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(fidelity), panel_eyes


def _preflight(args, model, train, validation, device, protocol, started):
    out = new_run(args.run_name)
    write_json(out / "protocol.json", protocol)
    selected = _patient_sample(train, NORMALIZER_EYES, NORMALIZER_SEED)
    selected.to_csv(out / "normalizer_train_eyes.csv", index=False)
    dataset = RestorationDataset(selected, DEFAULT_IMAGES, role="train", seed=0)
    stats = fit_normalizer(model, _loader(dataset, args.workers), device, True)
    write_json(out / "feature_normalizer.json", stats)
    print(f"Fitted normalization on {len(selected)} DR0 training eyes", flush=True)
    healthy = _patient_sample(validation.loc[validation.level.eq(0)], SYNTHETIC_EYES, SYNTHETIC_SEED)
    healthy.to_csv(out / "synthetic_dr0_eyes.csv", index=False)
    dataset = RestorationDataset(healthy, DEFAULT_IMAGES, role="healthy_validation", seed=SYNTHETIC_SEED)
    normalizer = normalizer_tensors(stats, device)
    rows, fidelity, panels = _run_synthetic(model, SyntheticSuite(dataset), args.workers, device, normalizer, out)
    if (len(rows) != SYNTHETIC_EYES * len(SCORES) * len(CONDITIONS)
            or not np.isfinite(rows.image_score).all() or (rows.field_pixels == 0).any()):
        raise ValueError("Incomplete or nonfinite DR0 check")
    if (fidelity.groupby("condition").changed_pixels.sum().loc[list(LESIONS) + [SHADED_LESION]] == 0).any():
        raise ValueError("Each lesion condition must change pixels")
    clean = rows.loc[rows.condition.eq("clean") & rows.score.eq(PRIMARY_SCORE)].set_index("image").image_score
    own = clean.astype(float)
    history = pd.read_csv(ARCHIVE / "validation_scores.csv", usecols=["image", PRIMARY_SCORE]).set_index("image")
    baseline = _assert_replay(own, history.loc[own.index, PRIMARY_SCORE])
    paired, summary = summarize_synthetic(rows)
    paired.to_csv(out / "synthetic_eye_scores.csv", index=False)
    summary.to_csv(out / "synthetic_metrics.csv", index=False)
    fidelity.to_csv(out / "synthetic_rgb_fidelity.csv", index=False)
    write_json(out / "preflight.json", {
        "status": "complete", "rgb_forward_and_encoder_equal": True, "baseline_replay": baseline,
        "synthetic_panel_eyes": panels, "normalizer_sha256": sha256_file(out / "feature_normalizer.json"),
        "synthetic_metrics_sha256": sha256_file(out / "synthetic_metrics.csv"),
        "seconds": perf_counter() - started,
    })
    print(f"Preflight complete: {out}", flush=True)


def _panel_metadata(validation, panel_eyes):
    if not panel_eyes:
        return {}
    requested = set(panel_eyes)
    if not requested.issubset(validation.image):
        raise ValueError("Panel eyes must belong to original validation")
    archived_panels = _read_json(ARCHIVE / "comparison_panels/manifest.json")["panels"]
    panel_meta = {row["image"]: row for row in archived_panels if row["image"] in requested}
    if set(panel_meta) != requested:
        raise ValueError("Some fixed panel eyes are absent from the archived panel manifest")
    return panel_meta


@torch.inference_mode()
def _real_scores(model, validation, workers, device, stats, out, panel_meta):
    dataset = RestorationDataset(validation, DEFAULT_IMAGES, role="real_validation", seed=0)
    normalizer = normalizer_tensors(stats, device)
    rows = []
    for number, batch in enumerate(_loader(dataset, workers), 1):
        restored, maps = score_batch(model, batch, device, True, normalizer)
        field = batch["field"].to(device, non_blocking=True)
        valid = map_fields(field)
        scores = {name: values.cpu().numpy() for name, values in image_scores(maps, valid).items()}
        for index, name in enumerate(batch["image"]):
            level = int(batch["level"][index])
            row = {
                "image": name, "patient_id": batch["patient_id"][index], "split": batch["split"][index],
                "level": level, "binary_label": int(level > 0),
                "field_pixels": int(batch["field"][index].sum()), **{key: value[index] for key, value in scores.items()},
            }
            rows.append(row)
            if name in panel_meta:
                example = panel_meta[name]
                if level != example["level"]:
                    raise ValueError(f"Archived panel {name} has a different DR grade")
                crops = [(f"{label}", example[key]) for label, key in
                         (("vessel_detail", "vessel_crop_xyxy"), ("residual_hotspot", "high_error_crop_xyxy"))]
                save_panel(out / "real_panels" / f"DR{level}" / name, f"{name} | DR{level} validation",
                           batch["original"][index], batch["observed"][index], restored[index],
                           batch["field"][index].numpy(), {key: value[index].cpu().numpy() for key, value in maps.items()},
                           {key: value[index].cpu().numpy() for key, value in valid.items()}, crops=crops)
        if number % 50 == 0 or len(rows) == len(dataset):
            print(f"Original validation: {len(rows)}/{len(dataset)} eyes", flush=True)
    write_json(out / "real_panels.json", panel_meta)
    return pd.DataFrame(rows)


def _quality_analysis(frame, out, protocol):
    evidence = QUALITY_AUDIT / "evidence"
    meta = evidence / "team_manifest.csv"
    labels = evidence / "Label_EyeQ_train.csv"
    provenance = _read_json(evidence / "provenance.json")["files"]
    for path in (meta, labels):
        if sha256_file(path) != provenance[path.name]["sha256"]:
            raise ValueError(f"Archived quality evidence hash mismatch: {path.name}")
    if (sha256_file(meta) != protocol["quality_manifest_sha256"]
            or sha256_file(labels) != protocol["eyeq_annotations_sha256"]):
        raise ValueError("Quality inputs changed since preflight")
    joined = attach_quality(frame, meta, labels)
    joined.to_csv(out / "validation_scores_with_quality.csv", index=False)
    pd.DataFrame(quality_associations(joined)).to_csv(out / "healthy_quality_associations.csv", index=False)
    groups = quality_subgroups(joined)
    subgroups, distribution = [], []
    for name, include in groups.items():
        cohort = joined.loc[include]
        print(f"Retrospective quality: {name} ({len(cohort)} eyes)", flush=True)
        for result in validation_metrics(cohort, dict(list(ENDPOINTS.items())[:2])):
            subgroups.append({"quality_cohort": name, **result})
        for level, part in cohort.groupby("level"):
            for score in SCORES:
                lower, median, upper = part[score].quantile((.25, .5, .75))
                distribution.append({"quality_cohort": name, "level": level, "score": score, "eyes": len(part),
                                     "patients": part.patient_id.nunique(), "q25": lower, "median": median, "q75": upper})
    pd.DataFrame(subgroups).to_csv(out / "quality_subgroup_metrics.csv", index=False)
    pd.DataFrame(distribution).to_csv(out / "quality_score_distributions.csv", index=False)


def _validation(args, model, validation, device, protocol, started):
    if not args.run_name or Path(args.run_name).name != args.run_name:
        raise ValueError("Specify a preflight run name")
    root = OUTPUT_ROOT / args.run_name
    verified = _read_json(root / "preflight.json")
    if (verified["status"] != "complete"
            or json.dumps(_read_json(root / "protocol.json"), sort_keys=True) != json.dumps(protocol, sort_keys=True)
            or sha256_file(root / "feature_normalizer.json") != verified["normalizer_sha256"]
            or sha256_file(root / "synthetic_metrics.csv") != verified["synthetic_metrics_sha256"]):
        raise ValueError("Run the matching fixed DR0 checks before original validation")
    panel_meta = _panel_metadata(validation, protocol["real_panel_eyes"])
    out = root / "validation"
    out.mkdir(exist_ok=False)
    frame = _real_scores(model, validation, args.workers, device, _read_json(root / "feature_normalizer.json"), out,
                         panel_meta)
    if not frame[METADATA].equals(validation[METADATA]) or not np.isfinite(frame[list(SCORES)]).all().all():
        raise ValueError("One finite score per method is required for every original validation eye")
    reference = read_reference_scores(ARCHIVE / "validation_scores.csv", validation, frame,
                                      [PRIMARY_SCORE, "field_pixels"])
    if not np.array_equal(frame.field_pixels.to_numpy(), reference.field_pixels.to_numpy()):
        raise ValueError("The baseline FOV disagrees with the archive")
    eyes = pd.Index(frame.image, name="image")
    replay = _assert_replay(frame.set_index("image")[PRIMARY_SCORE].astype(float),
                            reference.set_axis(eyes)[PRIMARY_SCORE])
    frame.to_csv(out / "validation_scores.csv", index=False)
    print("Original validation scores complete. Computing paired patient intervals.", flush=True)
    metrics = pd.DataFrame(validation_metrics(frame))
    metrics.to_csv(out / "validation_metrics.csv", index=False)
    archive = _read_json(ARCHIVE / "metrics.json")["dr0_vs_dr1_to_4"]["scores"][PRIMARY_SCORE]
    new = metrics.loc[metrics.endpoint.eq("dr0_vs_dr1_to_4") & metrics.score.eq(PRIMARY_SCORE)].iloc[0]
    replay.update(archived_auc=archive["roc_auc"]["value"], reproduced_auc=new.roc_auc,
                  archived_ap=archive["average_precision"]["value"], reproduced_ap=new.ap,
                  identical_field_pixel_counts=len(frame))
    write_json(out / "baseline_replay.json", replay)
    _quality_analysis(frame, out, protocol)
    write_json(out / "complete.json", {
        "eyes": len(frame), "patients": frame.patient_id.nunique(), "eyes_by_grade": frame.level.value_counts().to_dict(),
        "empty_field_eyes": int(frame.field_pixels.eq(0).sum()), "methods": len(SCORES), "workers": args.workers,
        "seconds": perf_counter() - started,
    })
    print(f"Validation and EyeQ analysis complete: {out}", flush=True)


def main():
    started = perf_counter()
    args = _arguments()
    panel_eyes = _panel_eyes(args.panel_protocol)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = compute_device("cuda", True)
    model, epoch, checkpoint_hash = _load_model(device)
    protocol = _protocol(epoch, checkpoint_hash, device, panel_eyes)
    train, validation = load_protocol(DEFAULT_MANIFEST)
    if args.stage == "preflight":
        _preflight(args, model, train, validation, device, protocol, started)
    else:
        _validation(args, model, validation, device, protocol, started)


if __name__ == "__main__":
    main()
