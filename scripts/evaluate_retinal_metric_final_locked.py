"""Score all original validation eyes with locked, training-fitted V4 readouts."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_retinal_metric_final_locked import load_model, model_key, prepared_inputs, run_path, training_receipts, verify_fitted
from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import METADATA, read_frame, read_json, run_path as archived_run_path
from src.retinal_metric_evaluation import QUALITIES
from src.retinal_metric_locked_readouts import READOUTS, load_representation, setup_umap
from src.retinal_metric_locked_validation import OVERALL, analysis_tier, bootstrap_tables, figures, score_blocks
from src.retinal_metric_long_data import permitted_cache
from src.retinal_metric_long_training import setup_long_cuda
from src.retinal_metric_representation import collect


ARCHIVE = "v4_final_20261201_222412_247"
VALIDATION_ROSTER_SHA256 = "281e9b00ea7b7cf63ca6312603c714293ba8a83b99b04090d55d188222cca803"
VALIDATION_QUALITY_SHA256 = "025237cdd8fb6de2058c355dc0275617e579ecacc800addaa02cf8111a845cc0"
SCOPE = "previously explored original validation"


def validation_roster(settings, training):
    if settings["cache_run"] != ARCHIVE:
        raise ValueError("The prepared run does not use the pinned original validation cache")
    source = archived_run_path(ARCHIVE)
    quality_file = source / "evaluation/A/predictions.csv"
    if (sha256_file(source / "evaluation_eyes.csv") != VALIDATION_ROSTER_SHA256
            or sha256_file(quality_file) != VALIDATION_QUALITY_SHA256):
        raise ValueError("The archived validation roster or EyeQ assignment changed")
    validation = read_frame(source, "evaluation_eyes.csv")
    # Read only cohort and EyeQ fields from the previous artifact.
    annotated = pd.read_csv(quality_file, usecols=[*METADATA, "quality"], dtype={"image": str, "patient_id": str})
    if (len(validation) != 5268 or not validation.image.is_unique or not validation.split.eq("val").all()
            or not validation.groupby("patient_id").size().eq(2).all() or set(validation.patient_id) & set(training.patient_id)
            or not annotated[METADATA].equals(validation[METADATA]) or not annotated.quality.isin(QUALITIES).all()):
        raise ValueError("Expected the complete, patient-disjoint original validation cohort")
    return validation.assign(quality=annotated.quality)


def locked_inputs(out):
    settings, cfg, training, _, _, targets, protocol = prepared_inputs(out)
    checkpoints = training_receipts(out, targets, cfg, protocol)
    checkpoints["A"] = cfg["checkpoint_sha256"]
    fitted = verify_fitted(out, checkpoints, protocol, sha256_file(out / "training_eyes.csv"), len(training))
    # No validation rows or images are accessed before every declared model and fitted readout passes integrity checks.
    frame = validation_roster(settings, training)
    return settings, cfg, frame, (("A", 0), *targets), protocol, checkpoints, fitted


def perturbation_blocks(model, cache, frame, cfg, device, *, frozen_reference):
    for family in ("brightness", "gamma", "contrast"):
        for strength in cfg["stress_levels"]:
            yield f"{family}_{strength:g}", collect(model, cache, frame, cfg, device, frozen_reference=frozen_reference,
                                                   extended=False, perturb=(family, (strength,)))


def _artifacts(path):
    return {file.relative_to(path).as_posix(): sha256_file(file) for file in sorted(path.rglob("*"))
            if file.is_file() and file != path / "complete.json"}


def _model_validation_receipt(path, key, checkpoint, fitted, protocol):
    return {"scope": SCOPE, "model": key, "validation_eyes": 5268, "protocol": protocol, "state_sha256": checkpoint,
            "readout_receipt_sha256": fitted, "validation_roster_sha256": VALIDATION_ROSTER_SHA256,
            "quality_source_sha256": VALIDATION_QUALITY_SHA256, "artifacts": _artifacts(path)}


def score(out):
    settings, cfg, frame, targets, protocol, checkpoints, fitted = locked_inputs(out)
    stamp = read_json(out / "prepared.json")["cache"]
    cache, _ = permitted_cache(settings, cfg, set(frame.image), stamp)
    with FileLock(out / ".validation.lock", timeout=0):
        setup_umap(out)
        device = setup_long_cuda(cfg)
        base = out / "validation"
        base.mkdir(exist_ok=True)
        for arm, step in targets:
            key = model_key(arm, step)
            destination = base / key
            if destination.exists():
                if read_json(destination / "complete.json") != _model_validation_receipt(
                        destination, key, checkpoints[key], fitted[key], protocol):
                    raise ValueError(f"Validation artifacts changed for {key}")
                continue
            gc.collect()
            torch.cuda.empty_cache()
            model = load_model(out, arm, step, cfg, device, protocol, checkpoints)
            paths = out / "readouts" / key
            bundles = {name: load_representation(paths, name) for name in READOUTS}
            blocks = collect(model, cache, frame, cfg, device, frozen_reference=arm == "A", extended=False)
            with TemporaryDirectory(prefix=".pending_", dir=base) as temp:
                staging = Path(temp)
                stress = perturbation_blocks(model, cache, frame, cfg, device, frozen_reference=arm == "A")
                score_blocks(staging, key, frame, blocks, bundles, cfg, perturbations=stress)
                write_json(staging / "complete.json", _model_validation_receipt(staging, key, checkpoints[key], fitted[key], protocol))
                staging.rename(destination)
            del model, blocks, bundles
            print(f"{key}: scored {len(frame)} locked validation eyes in both readouts", flush=True)


def summarize(out):
    _, cfg, validation, targets, protocol, checkpoints, fitted = locked_inputs(out)
    base = out / "validation"
    destination = base / "summary"
    with FileLock(out / ".validation.lock", timeout=0):
        if destination.exists():
            raise FileExistsError(destination)
        paths = {}
        receipts = {}
        for arm, step in targets:
            key = model_key(arm, step)
            path = base / key
            if read_json(path / "complete.json") != _model_validation_receipt(path, key, checkpoints[key], fitted[key], protocol):
                raise ValueError(f"Validation artifacts changed for {key}")
            receipts[key] = sha256_file(path / "complete.json")
            paths.update({(key, name): path / name for name in READOUTS})
        frames = {case: read_frame(path, "predictions.csv") for case, path in paths.items()}
        columns = [*METADATA, "quality"]
        if any(not frame[columns].equals(validation[columns]) for frame in frames.values()):
            raise ValueError("All scored cases must match the pinned original validation cohort and its EyeQ rows")
        tables = {file: pd.concat([pd.read_csv(path / f"{file}.csv") for path in paths.values()], ignore_index=True)
                  for file in ("metrics", "confusion_matrices", "per_grade", "grade_distances")}
        tables["photometric_metrics"] = pd.concat([pd.read_csv(path / "photometric_metrics.csv").assign(
            arm=key, representation=name, analysis_tier=analysis_tier(key, name))
            for (key, name), path in paths.items()], ignore_index=True)
        tables["embedding_diagnostics"] = pd.DataFrame([{"arm": key, "representation": name,
                                                         "analysis_tier": analysis_tier(key, name),
                                                         **read_json(path / "embedding_diagnostics.json")}
                                                        for (key, name), path in paths.items()])
        tables["confidence_intervals"], tables["paired_comparisons"] = bootstrap_tables(
            frames, tables["metrics"], draws=cfg["runtime"]["bootstrap_draws"], seed=cfg["seed"])
        with TemporaryDirectory(prefix=".pending_", dir=base) as temp:
            staging = Path(temp)
            for name, table in tables.items():
                table.to_csv(staging / f"{name}.csv", index=False)
            for tier in tables["metrics"].analysis_tier.unique():
                for filename in ("metrics", "paired_comparisons"):
                    table = tables[filename]
                    table.loc[table.analysis_tier.eq(tier)].to_csv(staging / f"{tier}_{filename}.csv", index=False)
            for name in ("confidence_intervals", "paired_comparisons"):
                table = tables[name]
                primary = table.loc[table.analysis_tier.eq("primary_protocol") & table["head"].eq("probe")
                                    & table.endpoint.eq(OVERALL) & table.metric.eq("macro_f1")]
                primary.to_csv(staging / f"primary_endpoint_{name}.csv", index=False)
            figures(staging, paths, frames, tables["confusion_matrices"])
            write_json(staging / "complete.json", {"scope": SCOPE, "protocol": protocol, "validation_eyes": len(validation),
                                                   "validation_patients": validation.patient_id.nunique(), "model_receipts": receipts,
                                                   "bootstrap_draws": cfg["runtime"]["bootstrap_draws"],
                                                   "primary_endpoint": "five-grade macro F1, original 256D linear probe, all eyes",
                                                   "selection": "predeclared development budgets"})
            staging.rename(destination)
    print(f"Locked original validation results in {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("score", "summarize"))
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    (score if args.stage == "score" else summarize)(run_path(args.run_name))


if __name__ == "__main__":
    main()
