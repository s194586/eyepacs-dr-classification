"""Eye-level ranking and paired resampling by patient."""
import numpy as np
from sklearn.metrics import (average_precision_score, cohen_kappa_score,
                             confusion_matrix, f1_score, roc_auc_score)


def ranked(y, score, weights):
    """Weighted AUC and AP with grouped ties. Columns are independent patient draws."""
    order = np.argsort(-score, kind="stable")
    start = np.r_[0, 1 + np.flatnonzero(np.diff(score[order]))]
    w = weights[order]
    pos = np.add.reduceat(w * y[order,None], start, axis=0)
    neg = np.add.reduceat(w, start, axis=0) - pos
    tp, fp = np.cumsum(pos,axis=0), np.cumsum(neg,axis=0)
    valid = (tp[-1] > 0) & (fp[-1] > 0)
    auc = (neg * (tp-.5*pos)).sum(0) / np.maximum(1, tp[-1]*fp[-1])
    ap = (pos*tp/np.maximum(1,tp+fp)).sum(0) / np.maximum(1, tp[-1])
    return np.where(valid, auc, np.nan), np.where(valid, ap, np.nan)


def high_recall(y, score, weights):
    """Highest score threshold attaining at least 95% recall in each patient draw."""
    order = np.argsort(-score, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(score[order]))]
    w = weights[order]
    pos = np.add.reduceat(w * y[order, None], starts, axis=0).cumsum(axis=0)
    neg = np.add.reduceat(w * (1 - y[order, None]), starts, axis=0).cumsum(axis=0)
    target = np.ceil(.95 * pos[-1])
    ix = (pos >= target).argmax(axis=0)
    col = np.arange(weights.shape[1])
    tp, fp = pos[ix, col], neg[ix, col]
    valid = (pos[-1] > 0) & (neg[-1] > 0)
    return {
        "precision_at_95_recall": np.where(valid, tp / np.maximum(1, tp + fp), np.nan),
        "specificity_at_95_recall": np.where(valid, 1 - fp / np.maximum(1, neg[-1]), np.nan),
        "achieved_recall": np.where(valid, tp / np.maximum(1, pos[-1]), np.nan),
        "threshold_at_95_recall": np.where(valid, score[order[starts[ix]]], np.nan),
    }


def binary(y, scores, weights):
    pred = scores >= .5
    tp, fp, tn, fn = [weights[b].sum(0) for b in (y & pred, ~y & pred, ~y & ~pred, y & ~pred)]
    auc, ap = ranked(y, scores, weights)
    return dict(roc_auc=auc, ap=ap, precision=tp / np.maximum(tp + fp, 1),
                recall=tp / np.maximum(tp + fn, 1), specificity=tn / np.maximum(tn + fp, 1),
                f1=2 * tp / np.maximum(2 * tp + fp + fn, 1),
                **high_recall(y.astype(int), scores, weights))


def summary(grades, scores, probabilities, early=None):
    y = grades >= 2
    values = binary(y, scores, np.ones((len(y), 1), dtype=np.int64))
    result = {k: v.item() for k, v in values.items()}
    result["confusion"] = confusion_matrix(y, scores >= .5, labels=[False, True]).tolist()
    count = probabilities.shape[1]
    if count in (4, 5):
        labels = grades if count == 5 else np.maximum(grades - 1, 0)
        pred = probabilities.argmax(1)
        result["grading"] = dict(macro_f1=f1_score(labels, pred, average="macro"),
                                 qwk=cohen_kappa_score(labels, pred, weights="quadratic"),
                                 confusion=confusion_matrix(labels, pred, labels=range(count)).tolist())
    if count == 5:
        use = grades <= 1
        for key, target, score in (("early", grades[use] == 1, early[use]),
                                   ("any", grades >= 1, 1 - probabilities[:, 0]),
                                   ("advanced", grades >= 3, probabilities[:, 3:].sum(1))):
            result[key] = dict(roc_auc=roc_auc_score(target, score),
                               ap=average_precision_score(target, score))
    return result


def paired(grades, patients, left, right, seed=18121, draws=2000):
    """Right minus left, using the same ordered eyes and resampled patients."""
    y = grades >= 2
    _, groups = np.unique(patients, return_inverse=True)
    n = groups.max() + 1
    rng = np.random.default_rng(seed)
    point = [binary(y, s, np.ones((len(y), 1), dtype=np.int64)) for s in (left, right)]
    parts = {k: [] for k in point[0]}
    for start in range(0, draws, 32):
        w = rng.multinomial(n, np.full(n, 1 / n), min(32, draws - start))[:, groups].T
        a, b = [binary(y, s, w) for s in (left, right)]
        valid = np.isfinite(a["roc_auc"]) & np.isfinite(b["roc_auc"])
        for k in parts:
            parts[k].append((b[k] - a[k])[valid])
    report = {}
    for k, chunks in parts.items():
        delta = np.concatenate(chunks)
        if not len(delta):
            raise ValueError("No bootstrap resamples with both classes")
        lo, hi = np.quantile(delta, [.025, .975])
        report[k] = dict(delta=(point[1][k] - point[0][k]).item(), lower=lo,
                         upper=hi, valid=len(delta))
    return report
