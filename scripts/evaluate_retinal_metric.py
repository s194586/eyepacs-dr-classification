"""Fit evaluation components on the training roster and score a prepared V4 experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_retinal_metric import _cuda_memory, _make_model, setup_cuda
from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import ARMS, METADATA, EyeCache, make_inputs, open_run, read_frame, read_json
from src.retinal_metric_evaluation import (
    attach_quality, centroid_predictions, classification_tables, collapse_diagnostics, eye_cosine_distance,
    fit_heads, geometry, paired_comparisons, prediction_frame, reference_pairs, summarize_stress, train_pca, unit_rows,
)


COMPARISONS = (("A", "B"), ("B", "C"), ("D", "C"), ("B", "B_triplet"), ("C", "C_clahe"),
               ("A", "A_clahe_shift"))


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("score", "summarize"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--arms", choices=tuple(ARMS), nargs="+")
    args = parser.parse_args()
    return args


def _load_model(root, arm, cfg, prepared, device):
    _, objective = ARMS[arm]
    model = _make_model(cfg, objective, device)
    if arm != "A":
        source = root / "arms" / arm
        checkpoint = source / "metric_model.pt"
        complete = read_json(source / "complete.json")
        if (complete["batch_schedule_sha256"] != prepared["artifacts"]["batch_schedule.csv"]
                or complete["updates"] != prepared["updates"] or sha256_file(checkpoint) != complete["weights_sha256"]):
            raise ValueError(f"{arm} does not match the prepared training protocol")
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if saved["arm"] != arm or saved["source_checkpoint_sha256"] != cfg["checkpoint_sha256"]:
            raise ValueError("Supervised weights have an unexpected checkpoint lineage")
        model.load_state_dict(saved["model_state"], strict=True)
    model.encoder.freeze(5)
    return model.eval()


@torch.inference_mode()
def _collect(model, cache, frame, mode, cfg, device, *, frozen=False, perturb=None):
    chunk = cfg["runtime"]["evaluation_batch"]
    chunks = [frame.image.iloc[start:start + chunk].tolist() for start in range(0, len(frame), chunk)]
    output, raw_norms, logits = [], [], []

    def inputs(images, pool):
        transformations = [perturb] * len(images) if perturb is not None else None
        return make_inputs(cache, images, mode, cfg, pool, transformations, paired=False)

    with ThreadPoolExecutor(max_workers=cfg["runtime"]["workers"]) as pool, ThreadPoolExecutor(1) as prefetch:
        pending = prefetch.submit(inputs, chunks[0], pool)
        for index in range(len(chunks)):
            rgb, field = pending.result()
            if index + 1 < len(chunks):
                pending = prefetch.submit(inputs, chunks[index + 1], pool)
            rgb = rgb.to(device, non_blocking=True).float().div_(255)
            descriptor = model.descriptor(rgb, field.to(device, non_blocking=True))
            if frozen:
                output.append(descriptor.cpu().numpy())
            else:
                z, vectors = model.embed(descriptor)
                output.append(z.cpu().numpy())
                raw_norms.append(vectors.norm(dim=1).cpu().numpy())
                if model.classifier is not None and perturb is None:
                    logits.append(model.classifier(z).cpu().numpy())
    return (np.concatenate(output), np.concatenate(raw_norms) if raw_norms else None,
            np.concatenate(logits) if logits else None)


def _embedding(values, norm, pca):
    if pca is not None:
        projected = pca.transform(values)
        z, norm = unit_rows(projected), np.linalg.norm(projected, axis=1)
    else:
        z = values
    if not np.isfinite(z).all() or not np.isfinite(norm).all():
        raise FloatingPointError("Nonfinite embeddings")
    return z, norm


def _store_clean(out, arm, frame, z, norm, centroids, probe, plot_pca, logits):
    predictions = prediction_frame(frame, z, centroids, probe, logits)
    predictions.to_csv(out / "predictions.csv", index=False)
    metrics, matrices = classification_tables(predictions, arm)
    metrics.to_csv(out / "metrics.csv", index=False)
    matrices.to_csv(out / "confusion_matrices.csv", index=False)
    geometry(z, frame).to_csv(out / "grade_distances.csv", index=False)
    write_json(out / "embedding_diagnostics.json", collapse_diagnostics(z, norm))
    np.savez_compressed(out / "evaluation_embeddings.npz", unit_embeddings=z, pre_normalization_norms=norm,
                        pca_coordinates=plot_pca.transform(z), pca_variance=plot_pca.explained_variance_ratio_)
    return predictions


def _stress(out, model, cache, arm, mode, frame, z, pca, centroids, predictions, cfg, device):
    pairs = reference_pairs(frame, cfg["seed"])
    pairs.to_csv(out / "photometric_references.csv", index=False)
    comparisons = {
        f"distance_{relation}": eye_cosine_distance(z, z[pairs[f"{relation}_reference_row"].to_numpy()])
        for relation in ("same", "adjacent", "far")
    }
    results = []
    for family in ("brightness", "gamma", "contrast"):
        for strength in cfg["stress_levels"]:
            values, norm, _ = _collect(model, cache, frame, mode, cfg, device, frozen=arm == "A",
                                      perturb=(family, (strength,)))
            altered, _ = _embedding(values, norm, pca)
            label, score = centroid_predictions(altered, centroids)
            condition = f"{family}_{strength:g}"
            results.append(frame.assign(
                condition=condition, cosine_drift=eye_cosine_distance(z, altered),
                centroid_score_change=score - predictions.centroid_dr_score.to_numpy(),
                centroid_flip=label != predictions.centroid_prediction.to_numpy(), **comparisons,
            ))
            print(f"{arm} {condition}: {len(frame)} development or validation eyes", flush=True)
    stress = pd.concat(results, ignore_index=True)
    stress.to_csv(out / "photometric_eyes.csv", index=False)
    measures = summarize_stress(stress, cfg["runtime"]["bootstrap_draws"], cfg["seed"])
    measures.insert(0, "arm", arm)
    measures.to_csv(out / "photometric_metrics.csv", index=False)


def _score(root, prepared, cfg, arm, fit, frame, cache, device):
    out = root / "evaluation" / arm
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    mode, _ = ARMS[arm]
    model = _load_model(root, arm, cfg, prepared, device)
    values, norm, _ = _collect(model, cache, fit, mode, cfg, device, frozen=arm == "A")
    pca = train_pca(values, 256, cfg["seed"]) if arm == "A" else None
    training_z, _ = _embedding(values, norm, pca)
    centroids, probe = fit_heads(training_z, fit, cfg["seed"])
    plot_pca = train_pca(training_z, 2, cfg["seed"])
    np.savez_compressed(out / "training_fitted_components.npz",
                        centroids=centroids, probe_classes=probe.classes_,
                        probe_coef=probe.coef_, probe_intercept=probe.intercept_,
                        plot_components=plot_pca.components_, plot_mean=plot_pca.mean_,
                        **({"embedding_components": pca.components_, "embedding_mean": pca.mean_}
                           if pca is not None else {}))
    values, norm, logits = _collect(model, cache, frame, mode, cfg, device, frozen=arm == "A")
    z, raw_norm = _embedding(values, norm, pca)
    predictions = _store_clean(out, arm, frame, z, raw_norm, centroids, probe, plot_pca, logits)
    print(f"{arm} clean scores complete: {len(fit)} training-fit and {len(frame)} evaluation eyes", flush=True)
    if arm == "A" and prepared["scope"] == "pilot":
        destination = root / "evaluation" / "A_clahe_shift"
        destination.mkdir(exist_ok=False)
        values, _, _ = _collect(model, cache, frame, "clahe", cfg, device, frozen=True)
        shifted, shifted_norm = _embedding(values, None, pca)
        decisions = _store_clean(destination, "A_clahe_shift", frame, shifted, shifted_norm, centroids, probe, plot_pca, None)
        frame.assign(cosine_drift=eye_cosine_distance(z, shifted),
                     centroid_flip=decisions.centroid_prediction.ne(predictions.centroid_prediction),
                     centroid_score_change=decisions.centroid_dr_score - predictions.centroid_dr_score).to_csv(
                         destination / "raw_to_clahe_eyes.csv", index=False)
        write_json(destination / "complete.json", {"fit_from": "A", "preprocessing": "clahe", "updates": 0,
                                                  "evaluation_eyes": len(frame), **_cuda_memory(device)})
    _stress(out, model, cache, arm, mode, frame, z, pca, centroids, predictions, cfg, device)
    write_json(out / "complete.json", {
        "arm": arm, "preprocessing": mode, "scope": prepared["scope"], "training_fit_eyes": len(fit),
        "evaluation_eyes": len(frame), "photometric_conditions": 6,
        "training_fit_sha256": prepared["artifacts"]["fit_eyes.csv"], "linear_probe_C": 1.0,
        "linear_probe_class_weight": "balanced", "seconds": perf_counter() - started, **_cuda_memory(device),
    })


def _summary(root, prepared, cfg, arms):
    summary = root / "summary"
    summary.mkdir(exist_ok=False)
    if "A" in arms and prepared["scope"] == "pilot":
        arms = (*arms, "A_clahe_shift")
    paths = {arm: root / "evaluation" / arm for arm in arms}
    complete = {arm: read_json(path / "complete.json") for arm, path in paths.items()}
    metrics = pd.concat([pd.read_csv(path / "metrics.csv") for path in paths.values()], ignore_index=True)
    frames = {arm: read_frame(path, "predictions.csv") for arm, path in paths.items()}
    confusions = pd.concat([pd.read_csv(path / "confusion_matrices.csv") for path in paths.values()], ignore_index=True)
    distances = pd.concat([pd.read_csv(path / "grade_distances.csv").assign(arm=arm)
                           for arm, path in paths.items()], ignore_index=True)
    diagnostics = pd.DataFrame([{"arm": arm, **read_json(path / "embedding_diagnostics.json")}
                                for arm, path in paths.items()])
    stress = pd.concat([pd.read_csv(path / "photometric_metrics.csv") for path in paths.values()
                        if (path / "photometric_metrics.csv").is_file()], ignore_index=True)
    paired = paired_comparisons(frames, metrics, [pair for pair in COMPARISONS if set(pair) <= set(paths)],
                                cfg["runtime"]["bootstrap_draws"], cfg["seed"])
    for filename, table in (
        ("metrics.csv", metrics), ("confusion_matrices.csv", confusions), ("grade_distances.csv", distances),
        ("embedding_diagnostics.csv", diagnostics), ("photometric_metrics.csv", stress), ("paired_metrics.csv", paired),
    ):
        table.to_csv(summary / filename, index=False)
    training = pd.DataFrame([read_json(root / "arms" / arm / "complete.json") for arm in arms
                             if (root / "arms" / arm / "complete.json").is_file()])
    training.drop(columns=["before_hashes", "after_hashes", "parameter_changes"], errors="ignore").to_csv(
        summary / "training_memory.csv", index=False)
    pd.DataFrame([{"arm": arm, **info} for arm, info in complete.items()]).to_csv(
        summary / "evaluation_memory.csv", index=False)
    from src.retinal_metric_plots import save_figures

    save_figures(root, summary, paths, frames, confusions, distances, cfg)
    write_json(summary / "complete.json", {"scope": prepared["scope"], "arms": arms,
                                          "evaluation_eyes": prepared["evaluation"]["eyes"]})
    print(f"Numerical results and figures: {summary}", flush=True)


def main():
    args = _arguments()
    root, prepared, cfg = open_run(args.run_name)
    if prepared["scope"] == "final" and not args.arms:
        raise ValueError("Select the final evaluation arms explicitly")
    arms = tuple(dict.fromkeys(args.arms or ARMS))
    if args.stage == "summarize":
        _summary(root, prepared, cfg, arms)
        return
    fit = read_frame(root, "fit_eyes.csv")
    raw = read_frame(root, "evaluation_eyes.csv")
    if set(fit.patient_id) & set(raw.patient_id) or not fit.split.eq("train").all():
        raise ValueError("Evaluation components must fit only on disjoint archived training patients")
    allowed = "train" if prepared["scope"] == "pilot" else "val"
    if not raw.split.eq(allowed).all() or len(raw) != prepared["evaluation"]["eyes"]:
        raise ValueError("The evaluation cohort is outside the prepared scope")
    frame = attach_quality(raw[METADATA], cfg["quality_manifest"])
    cache = EyeCache(root)
    device = setup_cuda(cfg)
    for arm in arms:
        _score(root, prepared, cfg, arm, fit, frame, cache, device)


if __name__ == "__main__":
    main()
