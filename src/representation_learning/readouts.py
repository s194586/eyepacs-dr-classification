"""Prediction paths on raw FP32 logits and frozen pre-projection features."""
import warnings

import numpy as np
from scipy.special import expit, softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .model import CHECKS, THRESHOLDS, verified


def normalized(values, center):
    x = values - center
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)


def direct(name, logits):
    raw = logits.astype(float)
    if name in THRESHOLDS:
        p = expit(raw)
        return p, p[:, THRESHOLDS[name].index(2)]
    p = softmax(raw, axis=1)
    return p, p[:, 1 if name == "V18" else 2:].sum(axis=1)


def fit_probe(x, grades, checkpoint, five=False):
    """Fit on fitting descriptors only. V15 adds a dedicated DR0 vs DR1 readout."""
    center = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    z = normalized(x, center)
    with threadpool_limits(limits=3), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(C=1., class_weight="balanced", max_iter=500)
        model.fit(z, grades if five else np.maximum(grades - 1, 0))
        result = dict(center=center, coef=model.coef_, intercept=model.intercept_,
                      classes=model.classes_, iterations=model.n_iter_, checkpoint=checkpoint)
        if five:
            use = grades <= 1
            scale = StandardScaler().fit(z[use])
            early = LogisticRegression(C=.1, max_iter=500).fit(scale.transform(z[use]), grades[use])
            coef = early.coef_[0] / scale.scale_
            result.update(binary_coef=coef, binary_intercept=early.intercept_[0] - coef @ scale.mean_)
    return result


def load_probe(net, path, sha=None):
    known = CHECKS.get(net.name, {})
    with np.load(verified(path, sha or known.get("probe.npz")), allow_pickle=False) as f:
        probe = {key: f[key] for key in f.files}
    if "checkpoint" in probe:
        if probe["checkpoint"].item() != net.checksum:
            raise ValueError("Probe fitted on a different checkpoint")
    elif net.checksum != known.get("selected.pt") or (sha and sha != known.get("probe.npz")):
        raise ValueError("Unbound probe")
    width = net.projection[0].in_features
    count = len(probe["classes"])
    shapes = {"center": (width,), "coef": (count, width), "intercept": (count,)}
    if count == 5:
        shapes.update(binary_coef=(width,), binary_intercept=())
    if count not in (4, 5) or not np.array_equal(probe["classes"], np.arange(count)):
        raise ValueError("Probe class ordering")
    if any(probe[k].shape != shape or not np.isfinite(probe[k]).all() for k, shape in shapes.items()):
        raise ValueError("Invalid probe parameters")
    return probe


def linear(probe, descriptor):
    z = normalized(descriptor, probe["center"])
    # Preserve the fitted dtype through the affine map, then use float64 softmax.
    p = softmax((z @ probe["coef"].T + probe["intercept"]).astype(float), axis=1)
    early = None
    if len(probe["classes"]) == 5:
        early = z @ probe["binary_coef"] + probe["binary_intercept"]
    return p, p[:, -3:].sum(axis=1), early
