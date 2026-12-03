"""Apply training-fitted readouts and summarize locked validation predictions."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.frozen_v3_analysis import ENDPOINTS
from src.inpainting_experiment import write_json
from src.retinal_metric_data import GRADES, METADATA
from src.retinal_metric_evaluation import (
    HEADS, METRICS, _paired_draws, classification_tables, collapse_diagnostics, eye_cosine_distance,
    geometry, reference_pairs, summarize_stress,
)
from src.retinal_metric_locked_readouts import READOUTS, coordinates, embed, predict
from src.retinal_metric_representation_plots import _legend, _panels, _scatter, plotting, save


OVERALL = "dr0_vs_dr1_to_4"
REPRESENTATION_NAMES = {"original256": "Original 256D", "centered768": "Training-mean-centered 768D"}


def analysis_tier(model, representation):
    if model == "C10000":
        return "exploratory_checkpoint"
    return "primary_protocol" if representation == "original256" else "secondary_readout"


def per_grade_results(confusions):
    rows = []
    predicted_columns = [f"pred_{grade}" for grade in GRADES]
    for (arm, cohort, head), group in confusions.groupby(["arm", "cohort", "head"], sort=False):
        matrix = group.sort_values("true_grade")[predicted_columns].to_numpy()
        actual, predicted, diagonal = matrix.sum(1), matrix.sum(0), matrix.diagonal()
        precision = np.divide(diagonal, predicted, out=np.zeros(5), where=predicted > 0)
        recall = np.divide(diagonal, actual, out=np.zeros(5), where=actual > 0)
        support = actual + predicted
        f1 = np.divide(2 * diagonal, support, out=np.zeros(5), where=support > 0)
        rows.extend({"arm": arm, "cohort": cohort, "head": head, "grade": grade, "eyes": actual[grade],
                     "predicted_eyes": predicted[grade], "precision": precision[grade], "recall": recall[grade],
                     "f1": f1[grade], "accuracy": diagonal.sum() / actual.sum()} for grade in GRADES)
    return pd.DataFrame(rows)


def score_blocks(out, arm, frame, blocks, bundles, cfg, *, perturbations=None):
    """Use frozen component bundles for all scores, stress views and display coordinates."""
    predictions, units = {}, {}
    for representation, (params, reducer) in bundles.items():
        destination = out / representation
        destination.mkdir(exist_ok=False)
        tier = analysis_tier(arm, representation)
        unit, norm = embed(blocks, params, representation)
        units[representation] = unit
        predictions[representation] = decision = predict(frame, unit, params)
        metrics, confusions = classification_tables(decision, arm)
        grades = per_grade_results(confusions)
        accuracy = grades.drop_duplicates(["arm", "cohort", "head"])[["arm", "cohort", "head", "accuracy"]]
        metrics = metrics.merge(accuracy, on=["arm", "cohort", "head"], validate="many_to_one")
        metrics.loc[metrics.endpoint.ne(OVERALL), "accuracy"] = np.nan
        for name, table in (("metrics", metrics), ("confusion_matrices", confusions), ("per_grade", grades.drop(columns="accuracy")),
                            ("grade_distances", geometry(unit, frame).assign(arm=arm))):
            table.assign(representation=representation, analysis_tier=tier).to_csv(destination / f"{name}.csv", index=False)
        decision.to_csv(destination / "predictions.csv", index=False)
        write_json(destination / "embedding_diagnostics.json", collapse_diagnostics(unit, norm))
        pca, umap = coordinates(unit, params, reducer)
        np.savez_compressed(destination / "evaluation_embeddings.npz", unit_embeddings=unit, pca=pca, umap=umap,
                            pca_variance=params["display_variance"])
    if perturbations is not None:
        score_photometric(out, frame, predictions, units, bundles, cfg, perturbations)


def score_photometric(out, frame, predictions, units, bundles, cfg, perturbations):
    references = reference_pairs(frame, cfg["seed"])
    references.to_csv(out / "photometric_references.csv", index=False)
    baseline = {name: {f"distance_{relation}": eye_cosine_distance(
        unit, unit[references[f"{relation}_reference_row"].to_numpy()]) for relation in ("same", "adjacent", "far")}
                for name, unit in units.items()}
    stress = {name: [] for name in units}
    for condition, blocks in perturbations:
        for name, (params, _) in bundles.items():
            changed, _ = embed(blocks, params, name)
            decision = predict(frame, changed, params)
            original = predictions[name]
            stress[name].append(frame.assign(condition=condition, cosine_drift=eye_cosine_distance(units[name], changed),
                                             centroid_score_change=decision.centroid_dr_score - original.centroid_dr_score,
                                             centroid_flip=decision.centroid_prediction.ne(original.centroid_prediction),
                                             probe_score_change=decision.probe_dr_score - original.probe_dr_score,
                                             probe_flip=decision.probe_prediction.ne(original.probe_prediction), **baseline[name]))
    for name, trials in stress.items():
        table = pd.concat(trials, ignore_index=True)
        table.to_csv(out / name / "photometric_eyes.csv", index=False)
        measures = summarize_stress(table, cfg["runtime"]["bootstrap_draws"], cfg["seed"])
        grade_rows = table.assign(grade=table.level.astype(str))
        probe = pd.concat((table.assign(grade="all"), grade_rows)).groupby(["condition", "grade"], sort=False)
        probe_measures = probe.agg(probe_flip_fraction=("probe_flip", "mean"),
                                   median_absolute_probe_score_change=("probe_score_change", lambda x: x.abs().median()))
        measures.merge(probe_measures.reset_index(), on=["condition", "grade"], validate="one_to_one").to_csv(
            out / name / "photometric_metrics.csv", index=False)


def comparisons(arms):
    order = [arm for arm in ("A", "D1200", "C1200", "D6000", "C10000") if arm in arms]
    categories = {("D1200", "C1200"): "matched_1200_objective", ("D1200", "D6000"): "cross_entropy_budget",
                  ("C1200", "D6000"): "independently_selected_budgets", ("C1200", "C10000"): "supcon_budget_exploratory"}
    for representation in READOUTS:
        for reference, variant in combinations(order, 2):
            category = categories.get((reference, variant), "exploratory_checkpoint" if variant == "C10000" else "frozen_v3_reference")
            yield (reference, representation), (variant, representation), category
    for arm in order:
        yield (arm, READOUTS[0]), (arm, READOUTS[1]), "within_checkpoint_readout"


def _interval(values):
    valid = np.isfinite(values)
    low, high = np.quantile(values[valid], (.025, .975)) if valid.any() else (np.nan, np.nan)
    return {"low": low, "high": high, "valid_draws": int(valid.sum())}


def bootstrap_tables(frames, metrics, *, draws, seed):
    """Reuse patient multiplicities for all models on each fixed endpoint."""
    reference = next(iter(frames.values()))[METADATA]
    if any(not frame[METADATA].equals(reference) for frame in frames.values()):
        raise ValueError("Paired comparisons require the identical ordered eye cohort")
    arm_pairs = list(comparisons({arm for arm, _ in frames}))
    point = metrics.loc[metrics.cohort.eq("all")].set_index(["arm", "representation", "head", "endpoint"])
    estimates, paired = [], []
    for endpoint, grades in ENDPOINTS.items():
        mask = reference.level.isin(grades)
        samples = {(arm, representation, head): _paired_draws(frame.loc[mask], head, draws, seed)
                   for (arm, representation), frame in frames.items() for head in HEADS}
        indices = range(len(METRICS)) if endpoint == OVERALL else range(3, len(METRICS))
        for (arm, representation, head), values in samples.items():
            for i in indices:
                metric = METRICS[i]
                estimates.append({"arm": arm, "representation": representation, "head": head, "endpoint": endpoint,
                                  "analysis_tier": analysis_tier(arm, representation), "metric": metric,
                                  "estimate": point.loc[(arm, representation, head, endpoint), metric],
                                  **_interval(values[:, i])})
        for first, second, category in arm_pairs:
            tier = ("exploratory_checkpoint" if "C10000" in (first[0], second[0]) else
                    "secondary_readout" if "centered768" in (first[1], second[1]) else "primary_protocol")
            for head in HEADS:
                ref, alt = (*first, head), (*second, head)
                difference = samples[alt] - samples[ref]
                for i in indices:
                    metric = METRICS[i]
                    paired.append({"reference": first[0], "variant": second[0], "reference_representation": first[1],
                                   "variant_representation": second[1], "comparison": category, "analysis_tier": tier,
                                   "head": head, "endpoint": endpoint, "metric": metric,
                                   "delta": point.loc[(*alt, endpoint), metric] - point.loc[(*ref, endpoint), metric],
                                   **_interval(difference[:, i])})
    return pd.DataFrame(estimates), pd.DataFrame(paired)


def figures(out, paths, frames, confusions, *, scope="Original validation"):
    base = out / "figures"
    base.mkdir(exist_ok=False)
    with TemporaryDirectory(prefix=".mpl_", dir=out) as temp:
        pyplot = plotting(Path(temp))
        for name in READOUTS:
            arms = [arm for arm, key in paths if key == name]
            title = REPRESENTATION_NAMES[name]
            for method in ("pca", "umap"):
                fig, axes = _panels(pyplot, len(arms), f"{scope} {method.upper()} · {title}")
                for arm, ax in zip(arms, axes, strict=True):
                    case = (arm, name)
                    with np.load(paths[case] / "evaluation_embeddings.npz", allow_pickle=False) as data:
                        _scatter(ax, data[method], frames[case].level.to_numpy())
                        variance = data["pca_variance"]
                    ax.set_title(f"{arm} (exploratory)" if arm == "C10000" else arm, loc="left")
                    if method == "pca":
                        ax.set(xlabel=f"PC1 ({variance[0]:.1%} training variance)", ylabel=f"PC2 ({variance[1]:.1%})")
                    else:
                        ax.set(xticks=[], yticks=[])
                _legend(fig, axes[0])
                save(pyplot, fig, base / f"{method}_{name}.png")
            for head in HEADS:
                fig, axes = _panels(pyplot, len(arms), f"{scope} {head} confusion · {title}")
                for arm, ax in zip(arms, axes, strict=True):
                    group = confusions.loc[confusions.arm.eq(arm) & confusions.representation.eq(name)
                                           & confusions.cohort.eq("all") & confusions["head"].eq(head)]
                    matrix = group.sort_values("true_grade")[[f"pred_{grade}" for grade in GRADES]].to_numpy()
                    rate = matrix / matrix.sum(1, keepdims=True).clip(min=1)
                    image = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
                    for row, col in np.ndindex(matrix.shape):
                        ax.text(col, row, f"{rate[row, col]:.0%}\n{matrix[row, col]}", ha="center", va="center", fontsize=7,
                                color="white" if rate[row, col] > .55 else "#192732")
                    ax.set(title=f"{arm} (exploratory)" if arm == "C10000" else arm, xticks=GRADES, yticks=GRADES,
                           xlabel="Predicted DR grade", ylabel="Observed DR grade")
                fig.colorbar(image, ax=axes, location="right", shrink=.7)
                save(pyplot, fig, base / f"confusions_{head}_{name}.png")
