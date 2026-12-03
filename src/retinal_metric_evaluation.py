"""Training-fitted classifiers and paired, patient-level V4 evaluation."""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.frozen_v3_analysis import ENDPOINTS, _rank_groups, _rank_metrics, patient_weights
from src.inpainting_experiment import project_path
from src.retinal_metric_data import GRADES, METADATA


HEADS = ("centroid", "probe")
METRICS = ("macro_f1", "balanced_accuracy", "qwk", "roc_auc", "ap")
QUALITIES = ("Good", "Usable", "Reject", "Unknown")


def unit_rows(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)


def attach_quality(frame, path):
    """Join only manual quality grades for the permitted evaluation eyes."""
    allowed = set(frame.split)
    expected = {key: (patient, grade, split) for key, patient, grade, split in
                frame[METADATA].itertuples(index=False, name=None)}
    known = {}
    with project_path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] not in allowed:
                continue
            image = row["image"]
            if image not in expected:
                continue
            quality = row["eyeq_quality"] or "Unknown"
            if (image in known or (row["patient_id"], int(row["level"]), row["split"]) != expected[image]
                    or quality not in QUALITIES):
                raise ValueError(f"Unexpected quality metadata for {image}")
            known[image] = quality
    if set(known) != set(expected):
        raise ValueError("Manual quality manifest does not cover the permitted cohort")
    return frame.assign(quality=frame.image.map(known))


def fit_heads(z, frame, seed):
    labels = frame.level.to_numpy()
    centroids = []
    for level in GRADES:
        where = labels == level
        patient, _ = pd.factorize(frame.loc[where, "patient_id"], sort=True)
        if not len(patient):
            raise ValueError(f"Fitting roster is missing grade {level}")
        weight = 1 / np.bincount(patient)[patient]
        centroids.append(np.average(z[where], axis=0, weights=weight))
    centroids = unit_rows(np.asarray(centroids, dtype=np.float32))
    probe = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=seed)
    probe.fit(z, labels)
    if tuple(probe.classes_) != GRADES or probe.n_iter_.max() >= probe.max_iter:
        raise ValueError("The fixed training-only linear probe did not converge for all grades")
    return centroids, probe


def centroid_predictions(z, centroids):
    similarity = z @ centroids.T
    return similarity.argmax(axis=1), similarity[:, 1:].max(axis=1) - similarity[:, 0]


def _softmax_probability(logits):
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def prediction_frame(frame, z, centroids, probe, logits=None):
    pred, margin = centroid_predictions(z, centroids)
    probability = probe.predict_proba(z)
    columns = {"centroid_prediction": pred, "centroid_dr_score": margin,
               "probe_prediction": probability.argmax(axis=1), "probe_dr_score": 1 - probability[:, 0]}
    if logits is not None:
        columns.update(ce_prediction=logits.argmax(axis=1), ce_dr_score=1 - _softmax_probability(logits)[:, 0])
    return frame.assign(**columns)


def classification_values(matrix):
    """Macro-F1, balanced accuracy and quadratic weighted kappa for 5x5 counts."""
    values = np.asarray(matrix, dtype=np.float64)
    diagonal = np.diagonal(values, axis1=-2, axis2=-1)
    actual, predicted = values.sum(axis=-1), values.sum(axis=-2)
    denominator = actual + predicted
    f1 = np.divide(2 * diagonal, denominator, where=denominator > 0, out=np.zeros_like(diagonal)).mean(axis=-1)
    recall = np.divide(diagonal, actual, where=actual > 0, out=np.zeros_like(diagonal))
    balanced = recall.sum(axis=-1) / (actual > 0).sum(axis=-1).clip(min=1)
    penalty = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    n = actual.sum(axis=-1)
    observed = (values * penalty).sum(axis=(-2, -1))
    expected = (actual[..., :, None] * predicted[..., None, :] * penalty).sum(axis=(-2, -1))
    agreement = np.divide(observed * n, expected, where=expected > 0, out=np.full_like(observed, np.nan))
    return np.stack((f1, balanced, 1 - agreement), axis=-1)


def classification_tables(frame, arm):
    rows, confusions = [], []
    heads = (*HEADS, "ce") if "ce_prediction" in frame else HEADS
    groups = {"all": frame, **{name.lower(): frame.loc[frame.quality.eq(name)] for name in QUALITIES}}
    for cohort, group in groups.items():
        if group.empty:
            continue
        for head in heads:
            prediction = group[f"{head}_prediction"]
            matrix = confusion_matrix(group.level, prediction, labels=GRADES)
            classification = dict(zip(METRICS[:3], classification_values(matrix), strict=True))
            confusions.extend({"arm": arm, "cohort": cohort, "head": head, "true_grade": actual,
                               **{f"pred_{k}": int(matrix[actual, k]) for k in GRADES}} for actual in GRADES)
            for endpoint, levels in ENDPOINTS.items():
                part = group.loc[group.level.isin(levels)]
                positive = part.level.gt(0)
                ranking = part[f"{head}_dr_score"]
                available = positive.any() and not positive.all()
                rows.append({
                    "arm": arm, "cohort": cohort, "head": head, "endpoint": endpoint, "eyes": len(part),
                    "patients": int(part.patient_id.nunique()), "positives": int(positive.sum()),
                    "prevalence": positive.mean(),
                    **(classification if endpoint == "dr0_vs_dr1_to_4" else dict.fromkeys(METRICS[:3], np.nan)),
                    "roc_auc": roc_auc_score(positive, ranking) if available else np.nan,
                    "ap": average_precision_score(positive, ranking) if available else np.nan,
                })
    return pd.DataFrame(rows), pd.DataFrame(confusions)


def geometry(z, frame):
    labels, patients = frame.level.to_numpy(), frame.patient_id.to_numpy()
    by_grade = {grade: np.flatnonzero(labels == grade) for grade in GRADES}
    pairs = []
    for i, first in by_grade.items():
        for j, second in by_grade.items():
            if i > j:
                continue
            eligible = patients[first, None] != patients[second]
            if i == j:
                eligible = np.triu(eligible, k=1)
            values = (1 - (z[first] @ z[second].T).clip(-1, 1))[eligible]
            q25, median, q75 = np.quantile(values, (.25, .50, .75))
            pairs.append({"first_grade": i, "second_grade": j, "eye_pairs": len(values),
                          "mean_distance": values.mean(), "q25": q25, "median": median, "q75": q75})
    return pd.DataFrame(pairs)


def collapse_diagnostics(z, raw_norm):
    covariance = np.cov(z, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance).clip(min=0)[::-1]
    mass = eigenvalues.sum()
    positive = eigenvalues[eigenvalues > 0]
    proportions = positive / mass if mass > 0 else positive
    rank = np.exp(-np.sum(proportions * np.log(proportions))) if len(positive) else 0
    return {
        "eyes": len(z), "dimensions": z.shape[1], "covariance_trace": mass,
        "effective_rank": rank, "first_pc_variance_fraction": proportions[0] if len(proportions) else 0,
        "mean_unit_vector_norm": np.linalg.norm(z.mean(axis=0)),
        "minimum_unit_norm": np.linalg.norm(z, axis=1).min(),
        "pre_normalization_norm_q05": np.quantile(raw_norm, .05),
        "pre_normalization_norm_median": np.median(raw_norm),
        "pre_normalization_norm_q95": np.quantile(raw_norm, .95),
        "pre_normalization_norm_zero": int(np.count_nonzero(raw_norm <= 1e-8)),
    }


def train_pca(train_vectors, components, seed):
    return PCA(n_components=components, whiten=False, svd_solver="randomized", random_state=seed).fit(train_vectors)


def reference_pairs(frame, seed):
    """Select fixed cross-patient candidates independently of any model's embeddings."""
    labels, patients, quality = (frame[key].to_numpy() for key in ("level", "patient_id", "quality"))
    rng = np.random.default_rng(seed)
    result = {}
    for relationship, eligible_grade in (
        ("same", lambda gap: gap == 0), ("adjacent", lambda gap: gap == 1), ("far", lambda gap: gap >= 2),
    ):
        indices, matched = [], []
        for patient, level, grade_of_quality in zip(patients, labels, quality, strict=True):
            different = patients != patient
            valid = different & eligible_grade(np.abs(labels - level))
            preferred = valid & (quality == grade_of_quality)
            indices.append(int(rng.choice(np.flatnonzero(preferred if preferred.any() else valid))))
            matched.append(bool(preferred.any()))
        result[f"{relationship}_reference_row"] = indices
        result[f"{relationship}_reference_eye"] = frame.image.iloc[indices].to_numpy()
        result[f"{relationship}_reference_grade"] = labels[indices]
        result[f"{relationship}_quality_matched"] = matched
    return frame.assign(**result)


def eye_cosine_distance(first, second):
    return 1 - np.einsum("ij,ij->i", first, second).clip(-1, 1)


def summarize_stress(stress, draws, seed):
    rows = []
    for condition, all_eyes in stress.groupby("condition", sort=False):
        for cohort, frame in [("all", all_eyes), *((str(grade), g) for grade, g in all_eyes.groupby("level"))]:
            drift, adjacent = frame.cosine_drift.to_numpy(), frame.distance_adjacent.to_numpy()
            exceeded = drift > adjacent
            flip = frame.centroid_flip.to_numpy(dtype=bool)
            row = {
                "condition": condition, "grade": cohort, "eyes": len(frame),
                "median_cosine_drift": np.median(drift), "p90_cosine_drift": np.quantile(drift, .9),
                **{f"median_{relation}_distance": frame[f"distance_{relation}"].median()
                   for relation in ("same", "adjacent", "far")},
                "fraction_drift_exceeds_adjacent": exceeded.mean(), "centroid_flip_fraction": flip.mean(),
                "median_absolute_centroid_score_change": frame.centroid_score_change.abs().median(),
            }
            if cohort == "all":
                order = np.argsort(drift, kind="stable")
                patient, group = pd.factorize(frame.patient_id, sort=True)
                draws_values = []
                for weights in patient_weights(len(group), draws, seed):
                    eye_weights = weights[:, patient]
                    n = eye_weights.sum(axis=1)
                    cumulative = eye_weights[:, order].cumsum(axis=1)
                    left = (cumulative > ((n - 1) // 2)[:, None]).argmax(axis=1)
                    right = (cumulative > (n // 2)[:, None]).argmax(axis=1)
                    medians = (drift[order[left]] + drift[order[right]]) / 2
                    draws_values.append(np.column_stack((medians, eye_weights @ exceeded / n, eye_weights @ flip / n)))
                limits = np.quantile(np.concatenate(draws_values), (.025, .975), axis=0)
                for index, key in enumerate(("median_cosine_drift", "fraction_drift_exceeds_adjacent", "centroid_flip_fraction")):
                    row[f"{key}_low"], row[f"{key}_high"] = limits[:, index]
            rows.append(row)
    return pd.DataFrame(rows)


def _paired_draws(frame, head, draws, seed):
    grade = frame.level.to_numpy()
    prediction = frame[f"{head}_prediction"].to_numpy()
    scores = frame[f"{head}_dr_score"].to_numpy()
    patient, unique = pd.factorize(frame.patient_id, sort=True)
    categories = grade * 5 + prediction
    order, starts = _rank_groups(scores)
    positive = grade[order] > 0
    out = []
    for weights in patient_weights(len(unique), draws, seed):
        per_eye = weights[:, patient]
        layout = categories + np.arange(len(weights))[:, None] * 25
        matrices = np.bincount(layout.ravel(), weights=per_eye.ravel(), minlength=len(weights) * 25)
        class_values = classification_values(matrices.reshape(-1, 5, 5))
        ordered = per_eye[:, order]
        pos = np.add.reduceat(ordered * positive, starts, axis=1, dtype=np.float64)
        neg = np.add.reduceat(ordered * ~positive, starts, axis=1, dtype=np.float64)
        out.append(np.column_stack((class_values, _rank_metrics(pos, neg))))
    return np.concatenate(out)


def paired_comparisons(frames, metrics, comparisons, draws, seed):
    """Paired differences on the natural cohort, sharing the same patient draws."""
    point = metrics.loc[metrics.cohort.eq("all") & metrics.endpoint.eq("dr0_vs_dr1_to_4")].set_index(["arm", "head"])
    reference_frame = next(iter(frames.values()))
    if any(not frame[METADATA].equals(reference_frame[METADATA]) for frame in frames.values()):
        raise ValueError("Model comparisons require identical, ordered evaluation eyes")
    results = {(arm, head): _paired_draws(frame, head, draws, seed)
               for arm, frame in frames.items() for head in HEADS}
    rows = []
    for reference, alternative in comparisons:
        for head in HEADS:
            delta = results[alternative, head] - results[reference, head]
            valid = np.isfinite(delta).all(axis=1)
            limits = np.quantile(delta[valid], (.025, .975), axis=0)
            for index, metric in enumerate(METRICS):
                rows.append({"reference": reference, "variant": alternative, "head": head, "metric": metric,
                             "delta": point.loc[(alternative, head), metric] - point.loc[(reference, head), metric],
                             "low": limits[0, index], "high": limits[1, index], "valid_draws": valid.sum()})
    return pd.DataFrame(rows)
