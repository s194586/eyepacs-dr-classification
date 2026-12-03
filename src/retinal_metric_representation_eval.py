"""Fixed training-only readouts for the frozen retinal representations."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.metrics import adjusted_rand_score, average_precision_score, confusion_matrix, normalized_mutual_info_score, roc_auc_score

from src.frozen_v3_analysis import ENDPOINTS
from src.inpainting_experiment import write_json
from src.retinal_metric_data import GRADES, METADATA, read_json
from src.retinal_metric_evaluation import (
    METRICS, _paired_draws, centroid_predictions, classification_values, fit_heads, geometry, train_pca, unit_rows,
)
from src.retinal_metric_representation import DESCRIPTORS, DIMENSIONS, MODELS, PROTOCOL, descriptor, open_study


def load_blocks(out, key, split):
    path = out / "features" / key
    receipt = read_json(path / "complete.json")
    if receipt["protocol"] != PROTOCOL:
        raise ValueError(f"Feature rows for {key} do not use the fixed inner partition")
    with np.load(path / f"{split}.npz", allow_pickle=False) as data:
        blocks = dict(data)
    if any(len(values) != receipt[f"{split}_eyes"] for values in blocks.values()):
        raise ValueError(f"Unexpected feature count for {key} on {split}")
    return blocks


def normalized_descriptors(fit_blocks, dev_blocks, name, seed):
    if name == "pca256":
        pca = train_pca(fit_blocks["pooled768"], 256, seed)
        return (unit_rows(pca.transform(fit_blocks["pooled768"])),
                unit_rows(pca.transform(dev_blocks["pooled768"])))
    fit, dev = descriptor(fit_blocks, name), descriptor(dev_blocks, name)
    if fit.shape[1] != DIMENSIONS[name] or dev.shape[1] != DIMENSIONS[name]:
        raise ValueError(f"Unexpected feature width for {name}")
    return (fit, dev) if name == "projection256" else (unit_rows(fit), unit_rows(dev))


def centered_descriptors(fit_blocks, dev_blocks, name, seed):
    if name == "pca256":
        order = train_pca(fit_blocks["pooled768"], 256, seed)
        fit, dev = (order.transform(blocks["pooled768"]) for blocks in (fit_blocks, dev_blocks))
    else:
        fit, dev = (descriptor(blocks, name) for blocks in (fit_blocks, dev_blocks))
    mean = fit.mean(axis=0, dtype=np.float64).astype(fit.dtype)
    return unit_rows(fit - mean), unit_rows(dev - mean)


def nearest(fit, dev, count=15, chunk=192):
    indices, similarities = [], []
    for first in range(0, len(dev), chunk):
        similarity = (dev[first:first + chunk] @ fit.T).clip(-1, 1)
        order = np.argsort(-similarity, axis=1, kind="stable")[:, :count].copy()
        indices.append(order)
        similarities.append(np.take_along_axis(similarity, order, axis=1))
    return np.concatenate(indices), np.concatenate(similarities)


def knn_readout(labels, cosine):
    """Cosine-weighted votes and a signed continuous DR affinity."""
    affinity = (1 + cosine) / 2
    votes = ((labels[..., None] == GRADES) * affinity[..., None]).sum(axis=1)
    score = (votes[:, 1:].sum(axis=1) - votes[:, 0]) / labels.shape[1]
    return votes.argmax(axis=1), score


def spherical_centers(z, weights, count, seed):
    """Training-only cosine Lloyd steps with three deterministic initializations."""
    best_loss, best = np.inf, None
    for trial in range(3):
        centers, _ = kmeans_plusplus(z, count, random_state=seed + trial)
        previous = None
        for _ in range(60):
            cosine = z @ centers.T
            assigned = cosine.argmax(axis=1)
            if np.array_equal(previous, assigned):
                break
            membership = assigned[None, :] == np.arange(count)[:, None]
            summed = (membership * weights) @ z
            empty = np.linalg.norm(summed, axis=1) < 1e-8
            summed[empty] = centers[empty]
            centers = unit_rows(summed)
            previous = assigned
        loss = weights @ (1 - (z @ centers.T).max(axis=1))
        if loss < best_loss:
            best_loss, best = loss, centers
    return best


def prototype_readout(fit, dev, roster, count, seed):
    centers = []
    for grade in GRADES:
        subset = roster.level.eq(grade)
        ids = pd.factorize(roster.loc[subset, "patient_id"], sort=True)[0]
        weights = (1 / np.bincount(ids)[ids]).astype(fit.dtype)
        centers.append(spherical_centers(fit[subset], weights, count, seed + 30 * grade))
    affinity = (dev @ np.concatenate(centers).T).reshape(len(dev), len(GRADES), count).max(axis=2)
    return grade_affinities(affinity)


def grade_affinities(affinity):
    return affinity.argmax(axis=1), affinity[:, 1:].max(axis=1) - affinity[:, 0]


def unsupervised_readout(fit, dev, y_fit, y_dev, seed):
    model = KMeans(n_clusters=5, n_init=10, random_state=seed).fit(fit)
    counts = confusion_matrix(y_fit, model.labels_, labels=GRADES)
    grades, clusters = linear_sum_assignment(counts / counts.sum(axis=1, keepdims=True), maximize=True)
    affinity = np.empty((len(dev), 5), dtype=dev.dtype)
    affinity[:, grades] = -model.transform(dev)[:, clusters]
    pred, score = grade_affinities(affinity)
    membership = model.predict(dev)
    diagnostics = {"ari_fit": adjusted_rand_score(y_fit, model.labels_), "ari_dev": adjusted_rand_score(y_dev, membership),
                   "nmi_fit": normalized_mutual_info_score(y_fit, model.labels_),
                   "nmi_dev": normalized_mutual_info_score(y_dev, membership),
                   "mapping_training_only": {int(k): int(g) for k, g in zip(clusters, grades, strict=True)}}
    return pred, score, diagnostics


def readouts(fit, dev, fit_rows, dev_rows, seed):
    centers, probe = fit_heads(fit, fit_rows, seed)
    prob = probe.predict_proba(dev)
    yield "probe", prob.argmax(axis=1), 1 - prob[:, 0], {}
    label, score = centroid_predictions(dev, centers)
    yield "centroid", label, score, {}
    indices, cosine = nearest(fit, dev)
    labels = fit_rows.level.to_numpy()[indices]
    for k in (1, 5, 15):
        label, score = knn_readout(labels[:, :k], cosine[:, :k])
        yield f"knn{k}", label, score, {}
    for k in (2, 4):
        label, score = prototype_readout(fit, dev, fit_rows, k, seed)
        yield f"prototypes{k}", label, score, {}
    label, score, diagnostics = unsupervised_readout(fit, dev, fit_rows.level, dev_rows.level, seed)
    yield "kmeans5", label, score, diagnostics


def evaluation_tables(rows, labels, scores):
    true = rows.level.to_numpy()
    matrix = confusion_matrix(true, labels, labels=GRADES)
    actual, predicted, tp = matrix.sum(axis=1), matrix.sum(axis=0), matrix.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(5), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(5), where=actual > 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(5), where=(actual + predicted) > 0)
    by_grade = [{"grade": grade, "eyes": actual[grade], "predicted_eyes": predicted[grade],
                 "precision": precision[grade], "recall": recall[grade], "f1": f1[grade],
                 **{f"pred_{g}": matrix[grade, g] for g in GRADES}} for grade in GRADES]
    class_metrics = dict(zip(METRICS[:3], classification_values(matrix), strict=True))
    endpoints = []
    for endpoint, grades in ENDPOINTS.items():
        selected = np.isin(true, grades)
        positive = true[selected] > 0
        endpoints.append({"endpoint": endpoint, "eyes": int(selected.sum()), "positives": int(positive.sum()),
                          "prevalence": positive.mean(), "roc_auc": roc_auc_score(positive, scores[selected]),
                          "ap": average_precision_score(positive, scores[selected]),
                          **(class_metrics if endpoint == "dr0_vs_dr1_to_4" else {})})
    return endpoints, by_grade


def covariance(values):
    eig = np.linalg.eigvalsh(np.cov(values, rowvar=False)).clip(min=0)[::-1]
    positive = eig[eig > 0]
    trace = positive.sum()
    q = positive / trace if trace > 0 else positive
    diagnostics = {"dimensions": values.shape[1], "eyes": len(values), "covariance_trace": trace,
                   "effective_rank": np.exp(-np.sum(q * np.log(q))) if len(q) else 0,
                   "first_pc_variance_fraction": eig[0] / trace if trace > 0 else 0,
                   "mean_unit_vector_norm": np.linalg.norm(values.mean(axis=0)),
                   "zero_vectors": int(np.count_nonzero(np.linalg.norm(values, axis=1) < 1e-8))}
    return eig, diagnostics


def score_model(out, key, fit_rows, dev_rows, cfg, *, names=None):
    fit_blocks = load_blocks(out, key, "fit")
    dev_blocks = load_blocks(out, key, "dev")
    if names is None:
        names = (*tuple(DESCRIPTORS)[:4], "pca256") if key == "A" else tuple(DESCRIPTORS)
    base = out / "scored"
    base.mkdir(exist_ok=True)
    destination = base / key
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".pending_", dir=base) as temp:
        staging = Path(temp)
        metrics, grades, distances, ranks, predictions, spectra, clustering, pca_points = [], [], [], [], [], {}, {}, {}
        for name in names:
            fit, dev = normalized_descriptors(fit_blocks, dev_blocks, name, cfg["seed"])
            if len(fit) != len(fit_rows) or len(dev) != len(dev_rows):
                raise ValueError("Features and the locked inner cohorts have different row counts")
            for split, vectors in (("fit", fit), ("dev", dev)):
                eig, diagnostics = covariance(vectors)
                spectra[f"{name}_{split}"] = eig
                ranks.append({"model": key, "representation": name, "split": split, **diagnostics})
            distances.append(geometry(dev, dev_rows).assign(model=key, representation=name))
            pca = train_pca(fit, 2, cfg["seed"])
            pca_points.update({name: pca.transform(dev), f"{name}_variance": pca.explained_variance_ratio_})
            for head, labels, scores, diagnostics in readouts(fit, dev, fit_rows, dev_rows, cfg["seed"]):
                identity = {"model": key, "representation": name, "head": head}
                endpoints, by_grade = evaluation_tables(dev_rows, labels, scores)
                metrics.extend({**identity, **row} for row in endpoints)
                grades.extend({**identity, **row} for row in by_grade)
                predictions.append(dev_rows[METADATA].assign(**identity, prediction=labels, dr_score=scores))
                if diagnostics:
                    clustering[name] = diagnostics
            print(f"{key} {name}: 8 fixed readouts evaluated", flush=True)
        for file, values in (("metrics", pd.DataFrame(metrics)), ("per_grade", pd.DataFrame(grades)),
                             ("grade_distances", pd.concat(distances)), ("rank", pd.DataFrame(ranks)),
                             ("predictions", pd.concat(predictions))):
            values.to_csv(staging / f"{file}.csv", index=False)
        np.savez(staging / "spectra.npz", **spectra)
        np.savez(staging / "pca.npz", **pca_points)
        write_json(staging / "clustering.json", clustering)
        write_json(staging / "complete.json", {"model": key, "protocol": PROTOCOL,
                                               "fit_eyes": len(fit_rows), "dev_eyes": len(dev_rows), "names": names})
        staging.rename(destination)


def score(out, keys=MODELS):
    _, cfg, _, fit, dev, _, _, _ = open_study()
    for key in keys:
        score_model(out, key, fit, dev, cfg)


def centered_probe(out, keys=MODELS):
    """One fixed sensitivity to feature means, keeping the probe recipe identical."""
    _, cfg, _, fit_rows, dev_rows, _, _, _ = open_study()
    destination = out / "centered_probe"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".pending_", dir=out) as temp:
        staging = Path(temp)
        metrics, grades = [], []
        for key in keys:
            fit_blocks, dev_blocks = (load_blocks(out, key, split) for split in ("fit", "dev"))
            names = (*tuple(DESCRIPTORS)[:4], "pca256") if key == "A" else tuple(DESCRIPTORS)
            cases = []
            for name in names:
                fit, dev = centered_descriptors(fit_blocks, dev_blocks, name, cfg["seed"])
                _, probe = fit_heads(fit, fit_rows, cfg["seed"])
                probabilities = probe.predict_proba(dev)
                labels, scores = probabilities.argmax(axis=1), 1 - probabilities[:, 0]
                identity = {"model": key, "representation": name, "head": "probe"}
                endpoints, by_grade = evaluation_tables(dev_rows, labels, scores)
                metrics.extend({**identity, **row} for row in endpoints)
                grades.extend({**identity, **row} for row in by_grade)
                cases.append(dev_rows[METADATA].assign(**identity, prediction=labels, dr_score=scores))
            pd.concat(cases).to_csv(staging / f"predictions_{key}.csv", index=False)
            print(f"{key}: training-mean-centered linear probes", flush=True)
        pd.DataFrame(metrics).to_csv(staging / "metrics.csv", index=False)
        pd.DataFrame(grades).to_csv(staging / "per_grade.csv", index=False)
        write_json(staging / "complete.json", {"models": keys, "protocol": PROTOCOL,
                                               "fit_eyes": len(fit_rows), "dev_eyes": len(dev_rows),
                                               "normalization": "subtract training mean, then L2 normalize each eye"})
        staging.rename(destination)


def paired_change(ref, alt, seed, draws=2000):
    if not ref[METADATA].reset_index(drop=True).equals(alt[METADATA].reset_index(drop=True)):
        raise ValueError("Paired patient inference needs identical eyes in identical order")
    rows = []
    for endpoint, levels in (("dr0_vs_dr1_to_4", GRADES), ("dr0_vs_dr1", (0, 1))):
        mask = ref.level.isin(levels).to_numpy()
        def boot(frame):
            subset = frame.loc[mask].rename(columns={"prediction": "probe_prediction", "dr_score": "probe_dr_score"})
            return _paired_draws(subset, "probe", draws, seed)

        def point(frame):
            return next(row for row in evaluation_tables(frame, frame.prediction, frame.dr_score)[0]
                        if row["endpoint"] == endpoint)

        delta = boot(alt) - boot(ref)
        ref_point, alt_point = point(ref), point(alt)
        for index, key in enumerate(METRICS):
            if key not in alt_point:
                continue
            values = delta[:, index]
            valid = np.isfinite(values)
            low, high = np.quantile(values[valid], (.025, .975))
            rows.append({"endpoint": endpoint, "metric": key, "delta": alt_point[key] - ref_point[key],
                         "low": low, "high": high, "valid_draws": int(valid.sum())})
    return rows
