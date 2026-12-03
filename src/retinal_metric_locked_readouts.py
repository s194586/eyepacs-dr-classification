"""Fit and apply the locked V4 readouts with separate training and inference entry points."""

from __future__ import annotations

import os
import sys

from joblib import dump, load
import numpy as np

from src.inpainting_experiment import PROJECT_ROOT, sha256_file
from src.retinal_metric_data import GRADES
from src.retinal_metric_evaluation import _softmax_probability, centroid_predictions, fit_heads, train_pca, unit_rows


READOUTS = ("original256", "centered768")
UMAP_SPEC = {"n_neighbors": 15, "min_dist": .1, "metric": "cosine", "n_epochs": 300, "n_jobs": 1}
UMAP_DIMS = 50
UMAP_VERSION = "0.5.12"
UMAP_VENDOR = PROJECT_ROOT / "results/retinal_metric_representation/v4_representation_20261202_01/umap_vendor"


def setup_umap(root):
    cache = root / ".umap_cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache.resolve()))
    if UMAP_VENDOR.is_dir() and str(UMAP_VENDOR) not in sys.path:
        sys.path.append(str(UMAP_VENDOR))
    from umap import UMAP, __version__

    if __version__ != UMAP_VERSION:
        raise ValueError(f"Expected umap-learn {UMAP_VERSION}, found {__version__}")
    return UMAP


def pca_transform(values, mean, components):
    return values @ components.T - mean @ components.T


def embed(blocks, params, representation):
    if representation == "centered768":
        raw = blocks["pooled768"] - params["training_mean"]
    elif "embedding_components" in params:
        raw = pca_transform(blocks["pooled768"], params["embedding_mean"], params["embedding_components"])
    else:
        unit = blocks["projection256"]
        norms = blocks["projection256_norm"]
        return unit, norms
    return unit_rows(raw), np.linalg.norm(raw, axis=1)


def predict(frame, unit, params):
    label, margin = centroid_predictions(unit, params["centroids"])
    probability = _softmax_probability(unit @ params["probe_coef"].T + params["probe_intercept"])
    return frame.assign(centroid_prediction=label, centroid_dr_score=margin,
                        probe_prediction=params["probe_classes"][probability.argmax(axis=1)],
                        probe_dr_score=1 - probability[:, 0])


def coordinates(unit, params, reducer):
    pca = pca_transform(unit, params["display_mean"], params["display_components"])
    reduced = pca_transform(unit, params["umap_mean"], params["umap_components"])
    umap = reducer.transform(reduced)
    if pca.shape != umap.shape or pca.shape != (len(unit), 2) or not np.isfinite(umap).all():
        raise ValueError("Training-fitted display transforms returned unexpected coordinates")
    return pca, umap


def fit_representation(out, blocks, training, umap_rows, seed, representation, *, frozen_reference, umap_class):
    if not training.split.eq("train").all() or len(training) != len(blocks["pooled768"]):
        raise ValueError("Readouts require the training partition in feature-row order")
    params = {}
    if representation == "centered768":
        params["training_mean"] = blocks["pooled768"].mean(axis=0, dtype=np.float64).astype(np.float32)
    elif frozen_reference:
        pca = train_pca(blocks["pooled768"], 256, seed)
        params.update(embedding_mean=pca.mean_, embedding_components=pca.components_)
    unit, _ = embed(blocks, params, representation)
    centroids, probe = fit_heads(unit, training, seed)
    plot_pca = train_pca(unit, 2, seed)
    umap_pca = train_pca(unit, UMAP_DIMS, seed)
    reducer = umap_class(**UMAP_SPEC, random_state=seed, transform_seed=seed).fit(umap_pca.transform(unit[umap_rows]))
    params.update(centroids=centroids, probe_classes=probe.classes_, probe_coef=probe.coef_,
                  probe_intercept=probe.intercept_, display_mean=plot_pca.mean_, display_components=plot_pca.components_,
                  display_variance=plot_pca.explained_variance_ratio_, umap_mean=umap_pca.mean_,
                  umap_components=umap_pca.components_)
    np.savez_compressed(out / f"{representation}.npz", **params)
    dump(reducer, out / f"{representation}_umap.joblib", compress=3)


def load_representation(path, representation):
    with np.load(path / f"{representation}.npz", allow_pickle=False) as data:
        params = dict(data)
    dimension = 768 if representation == "centered768" else 256
    if (params["centroids"].shape != (5, dimension) or params["probe_coef"].shape != (5, dimension)
            or params["display_components"].shape != (2, dimension) or params["umap_components"].shape != (UMAP_DIMS, dimension)
            or tuple(params["probe_classes"]) != GRADES or not all(np.isfinite(value).all() for value in params.values())):
        raise ValueError(f"Invalid fitted readout dimensions for {representation}")
    return params, load(path / f"{representation}_umap.joblib")


def fitted_artifacts(path):
    files = [filename for name in READOUTS for filename in (f"{name}.npz", f"{name}_umap.joblib")]
    return {name: sha256_file(path / name) for name in files}
