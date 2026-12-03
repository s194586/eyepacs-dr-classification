"""Summarize development milestones and paired representation comparisons."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import read_frame, read_json
from src.retinal_metric_representation import MILESTONES, MODELS, PROTOCOL, STUDY, open_study
from src.retinal_metric_representation_eval import paired_change


def saved_milestones():
    source = STUDY / "summaries/C010000_D010000"
    history = pd.read_csv(source / "training_history.csv")
    milestones = pd.read_csv(source / "development_milestones.csv")
    coverage = pd.read_csv(source / "patient_coverage.csv")
    coverage = coverage.loc[coverage["update"].isin(MILESTONES)]
    if not coverage.loc[coverage.arm.eq("C")].drop(columns="arm").reset_index(drop=True).equals(
            coverage.loc[coverage.arm.eq("D")].drop(columns="arm").reset_index(drop=True)):
        raise ValueError("The archived arms disagree on patient coverage")
    summaries = []
    for row in milestones.itertuples(index=False):
        directory = STUDY / "arms" / row.arm / "checkpoints" / f"update_{row.update:06d}"
        receipt = read_json(directory / "checkpoint.json")
        if (receipt["protocol_sha256"] != PROTOCOL or receipt["update"] != row.update
                or any(not np.isclose(getattr(row, field), value, atol=1e-12, rtol=0)
                       for field, value in receipt["development"].items())):
            raise ValueError("Archived milestone summary and checkpoint receipt disagree")
        last = history.loc[history.arm.eq(row.arm) & history["update"].between(row.update - 199, row.update)]
        if len(last) != 200 or last.views_seen.iloc[-1] != row.views_seen:
            raise ValueError("Archived training history is incomplete")
        summaries.append({"arm": row.arm, "update": row.update, "median_loss_last_200": last.loss.median(),
                          "ema_loss_at_milestone": last.loss_ema.iloc[-1], "head_lr": last.head_lr.iloc[-1],
                          "encoder_lr": last.encoder_lr.iloc[-1]})
    return milestones.merge(pd.DataFrame(summaries), on=["arm", "update"], validate="one_to_one"), coverage


def selected_comparisons():
    for key in ("C1200", "C10000", "D1200", "D6000"):
        for representation in ("projection512", "pooled768"):
            yield (key, "projection256", "probe"), (key, representation, "probe")
        for representation in ("multiscale1024", "spatial1536", "spatial2048"):
            yield (key, "pooled768", "probe"), (key, representation, "probe")
    for name in ("projection256", "pooled768", "spatial1536"):
        yield ("C1200", name, "probe"), ("C10000", name, "probe")
        yield ("D1200", name, "probe"), ("C1200", name, "probe")
        yield ("C1200", name, "probe"), ("D6000", name, "probe")
    yield ("D1200", "projection256", "centroid"), ("C1200", "projection256", "centroid")


def summarize(out):
    _, cfg, _, _, _, _, _, _ = open_study()
    source = out / "scored"
    destination = out / "summary"
    if destination.exists():
        raise FileExistsError(destination)

    @lru_cache(maxsize=5)
    def predictions(key):
        return read_frame(source / key, "predictions.csv")

    def select(identity):
        key, name, head = identity
        table = predictions(key)
        return table.loc[table.representation.eq(name) & table["head"].eq(head)].reset_index(drop=True)

    with TemporaryDirectory(prefix=".pending_", dir=out) as temp:
        staging = Path(temp)
        combined = {}
        for file in ("metrics", "per_grade", "grade_distances", "rank"):
            table = pd.concat([pd.read_csv(source / key / f"{file}.csv") for key in MODELS], ignore_index=True)
            table.to_csv(staging / f"{file}.csv", index=False)
            combined[file] = table
        clustering = []
        for key in MODELS:
            for name, results in read_json(source / key / "clustering.json").items():
                clustering.append({"model": key, "representation": name, **results})
        pd.DataFrame(clustering).to_csv(staging / "kmeans_diagnostics.csv", index=False)
        milestones, coverage = saved_milestones()
        milestones.to_csv(staging / "long_milestones.csv", index=False)
        coverage.to_csv(staging / "long_patient_coverage.csv", index=False)
        old = pd.read_csv(STUDY / "summaries/C010000_D010000/paired_development.csv")
        old.to_csv(staging / "long_paired_development.csv", index=False)

        checks = []
        metrics = combined["metrics"]
        ranks = combined["rank"]
        for row in milestones.itertuples(index=False):
            key = f"{row.arm}{row.update}"
            model = metrics.loc[metrics.model.eq(key) & metrics.representation.eq("projection256")]
            overall = model.loc[model.endpoint.eq("dr0_vs_dr1_to_4")].set_index("head")
            mild = model.loc[model.endpoint.eq("dr0_vs_dr1")].set_index("head")
            rank = ranks.loc[ranks.model.eq(key) & ranks.representation.eq("projection256") & ranks.split.eq("dev")]
            for name, new in {
                "probe_macro_f1": overall.loc["probe", "macro_f1"], "probe_roc_auc": overall.loc["probe", "roc_auc"],
                "probe_ap": overall.loc["probe", "ap"], "centroid_roc_auc": overall.loc["centroid", "roc_auc"],
                "dr0_vs_dr1_probe_auc": mild.loc["probe", "roc_auc"],
                "development_effective_rank": rank.effective_rank.iloc[0],
            }.items():
                verified = getattr(row, name)
                checks.append({"model": key, "metric": name, "saved": verified, "recomputed": new,
                               "difference": new - verified})
        pd.DataFrame(checks).to_csv(staging / "baseline_reproduction.csv", index=False)

        paired = []
        for ref, alt in selected_comparisons():
            identity = {"reference": "/".join(ref), "variant": "/".join(alt)}
            paired.extend({**identity, **row} for row in paired_change(
                select(ref), select(alt), cfg["seed"], cfg["runtime"]["bootstrap_draws"]))
        pd.DataFrame(paired).to_csv(staging / "paired_development.csv", index=False)
        write_json(staging / "complete.json", {"models": MODELS, "protocol": PROTOCOL,
                                               "fit_eyes": 3072, "development_eyes": 3690,
                                               "readout_cases": metrics[["model", "representation", "head"]].drop_duplicates().shape[0],
                                               "prepared_sha256": sha256_file(STUDY / "prepared.json")})
        staging.rename(destination)
    print(f"Frozen summary in {destination}", flush=True)


def readout_contrasts(out):
    _, cfg, _, _, _, _, _, _ = open_study()
    cases = (
        ("unit", "A", "pooled768", "probe", "centered", "A", "pooled768", "probe"),
        ("unit", "C1200", "pooled768", "probe", "centered", "C1200", "pooled768", "probe"),
        ("unit", "C1200", "projection256", "probe", "centered", "C1200", "pooled768", "probe"),
        ("centered", "C1200", "pooled768", "probe", "centered", "C10000", "pooled768", "probe"),
        ("unit", "C10000", "projection256", "probe", "centered", "C10000", "pooled768", "probe"),
        ("centered", "C10000", "projection256", "probe", "centered", "C10000", "pooled768", "probe"),
        ("unit", "C1200", "projection256", "probe", "unit", "C1200", "projection256", "knn5"),
        ("unit", "D6000", "projection256", "probe", "unit", "D6000", "projection256", "knn5"),
        ("unit", "D6000", "projection256", "centroid", "unit", "D6000", "projection256", "knn5"),
        ("unit", "C1200", "projection256", "centroid", "unit", "C1200", "projection256", "prototypes4"),
    )

    @lru_cache(maxsize=5)
    def predictions(normalization, model):
        if normalization == "centered":
            return read_frame(out / "centered_probe", f"predictions_{model}.csv")
        return read_frame(out / "scored" / model, "predictions.csv")

    def select(identity):
        normalization, model, name, head = identity
        table = predictions(normalization, model)
        return table.loc[table.representation.eq(name) & table["head"].eq(head)].reset_index(drop=True)

    paired = []
    for pair in cases:
        ref, alt = pair[:4], pair[4:]
        paired.extend({"reference": "/".join(ref), "variant": "/".join(alt), **row} for row in paired_change(
            select(ref), select(alt), cfg["seed"], cfg["runtime"]["bootstrap_draws"]))
    with (out / "readout_contrasts.csv").open("x", encoding="utf-8", newline="") as file:
        pd.DataFrame(paired).to_csv(file, index=False)
