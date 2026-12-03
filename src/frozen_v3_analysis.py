"""Paired validation inference and synthetic localization summaries for frozen V3."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.frozen_v2_evaluation import METADATA
from src.frozen_v3_scoring import PRIMARY_SCORE, SCORES


ENDPOINTS = {
    "dr0_vs_dr1_to_4": (0, 1, 2, 3, 4), "dr0_vs_dr2_to_4": (0, 2, 3, 4),
    **{f"dr0_vs_dr{grade}": (0, grade) for grade in range(1, 5)},
}
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42
QUALITY_LEVELS = ("Good", "Usable", "Reject", "Unknown")


def _rank_groups(scores):
    order = np.argsort(-scores, kind="stable")
    return order, np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]


def _rank_metrics(positive, negative):
    """Weighted AUC and non-interpolated AP for descending, tie-pooled bins."""
    tp, fp = positive.cumsum(axis=-1), negative.cumsum(axis=-1)
    n_pos, n_neg = tp[..., -1], fp[..., -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (positive * (n_neg[..., None] - fp + 0.5 * negative)).sum(axis=-1) / (n_pos * n_neg)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = (positive * precision).sum(axis=-1) / n_pos
    valid = (n_pos > 0) & (n_neg > 0)
    return np.where(np.asarray(valid)[..., None], np.stack((auc, ap), axis=-1), np.nan)


def localization(values, valid, field, lesion):
    """Exact pixel-weighted ranking of the map expanded by nearest neighbor."""
    stride = field.shape[0] // values.shape[0]
    h, w = values.shape
    if not valid.any():
        return np.nan, np.nan, np.nan, np.nan, np.nan
    in_field = field.reshape(h, stride, w, stride).sum(axis=(1, 3))[valid]
    changed = (field & lesion).reshape(h, stride, w, stride).sum(axis=(1, 3))[valid]
    values = values[valid]
    positive = changed.sum()
    negative = in_field.sum() - positive
    prevalence = positive / (positive + negative)
    if not positive or not negative:
        return np.nan, np.nan, np.nan, np.nan, prevalence
    unchanged = in_field - changed
    order, starts = _rank_groups(values)
    auc, ap = _rank_metrics(np.add.reduceat(changed[order], starts, dtype=np.float64),
                            np.add.reduceat(unchanged[order], starts, dtype=np.float64))
    return auc, ap, (values * changed).sum() / positive, (values * unchanged).sum() / negative, prevalence


def patient_weights(patients, draws, seed):
    """Draw whole patients with replacement, in bounded-size batches."""
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 64):
        size = min(64, draws - start)
        indices = rng.integers(patients, size=(size, patients))
        flat = (indices + np.arange(size)[:, None] * patients).ravel()
        yield np.bincount(flat, minlength=size * patients).reshape(size, patients)


def paired_rankings(frame, positive, scores=SCORES, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Use one set of patient draws for every configuration within the endpoint."""
    labels = np.asarray(positive, dtype=bool)
    if not labels.any() or labels.all():
        raise ValueError("Ranking needs both classes")
    patient, unique = pd.factorize(frame.patient_id, sort=True)
    n_patients = len(unique)
    batches = tuple(patient_weights(n_patients, draws, seed))
    estimates = np.empty((draws, len(scores), 2))
    points = []
    for index, name in enumerate(scores):
        values = frame[name].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite score in {name}")
        order, starts = _rank_groups(values)
        sorted_labels = labels[order]
        sorted_patients = patient[order]
        points.append((roc_auc_score(labels, values), average_precision_score(labels, values)))
        offset = 0
        # Sorted rankings and patient multiplicities avoid sorting the eyes on every draw.
        for batch in batches:
            weights = batch[:, sorted_patients]
            pos = np.add.reduceat(weights * sorted_labels, starts, axis=1, dtype=np.float64)
            neg = np.add.reduceat(weights * ~sorted_labels, starts, axis=1, dtype=np.float64)
            estimates[offset:offset + len(batch), index] = _rank_metrics(pos, neg)
            offset += len(batch)
    points = np.asarray(points)
    valid = np.isfinite(estimates).all(axis=(1, 2))
    estimates = estimates[valid]
    ci = np.quantile(estimates, (.025, .975), axis=0) if len(estimates) else np.full((2, len(scores), 2), np.nan)
    baseline = list(scores).index(PRIMARY_SCORE)
    deltas = points - points[baseline]
    delta_ci = (np.quantile(estimates - estimates[:, baseline:baseline + 1], (.025, .975), axis=0)
                if len(estimates) else np.full_like(ci, np.nan))
    for index, name in enumerate(scores):
        yield {
            "score": name, "eyes": len(frame), "patients": n_patients, "positives": int(labels.sum()),
            "prevalence": labels.mean(), "bootstrap_draws": draws, "bootstrap_valid": int(valid.sum()),
            "roc_auc": points[index, 0], "auc_low": ci[0, index, 0], "auc_high": ci[1, index, 0],
            "ap": points[index, 1], "ap_low": ci[0, index, 1], "ap_high": ci[1, index, 1],
            "delta_auc": deltas[index, 0], "delta_auc_low": delta_ci[0, index, 0],
            "delta_auc_high": delta_ci[1, index, 0], "delta_ap": deltas[index, 1],
            "delta_ap_low": delta_ci[0, index, 1], "delta_ap_high": delta_ci[1, index, 1],
        }


def validation_metrics(frame, endpoints=ENDPOINTS):
    for endpoint, levels in endpoints.items():
        part = frame.loc[frame.level.isin(levels)]
        for result in paired_rankings(part, part.level.gt(0)):
            yield {"endpoint": endpoint, **result}


def attach_quality(frame, manifest, annotations):
    """Join the previous audit's frozen metadata to original validation scores."""
    meta = pd.read_csv(manifest, dtype={"image": str, "patient_id": str}, keep_default_na=False)
    meta = meta.loc[meta.split.eq("val")]
    quality_columns = ["eyeq_quality", "keep", "p_reject", "exclude_reason"]
    joined = frame.merge(meta[[*METADATA, *quality_columns]], how="left", on=METADATA, validate="one_to_one")
    if (len(meta) != len(frame) or not joined.keep.isin((0, 1)).all()
            or not joined.eyeq_quality.isin(("", *QUALITY_LEVELS[:-1])).all()
            or not joined.p_reject.between(0, 1).all()):
        raise ValueError("Team quality metadata does not match the validation roster")
    eyeq = pd.read_csv(annotations, dtype={"image": str})
    eyeq = eyeq.assign(image=eyeq.image.str.removesuffix(".jpeg")).set_index("image", verify_integrity=True)
    verified = joined.image.map(eyeq.quality.map(dict(enumerate(QUALITY_LEVELS[:-1]))))
    if not joined.eyeq_quality.eq(verified.fillna("")).all():
        raise ValueError("Team and source EyeQ labels disagree on validation eyes")
    return joined.assign(eyeq_quality=joined.eyeq_quality.replace("", "Unknown"))


def quality_subgroups(frame):
    return {
        "team_retained": frame.keep.eq(1), "team_rejected": frame.keep.eq(0),
        **{f"eyeq_{quality.lower()}": frame.eyeq_quality.eq(quality) for quality in QUALITY_LEVELS},
        "eyeq_good_usable": frame.eyeq_quality.isin(("Good", "Usable")),
    }


def quality_associations(frame):
    healthy = frame.loc[frame.level.eq(0)]
    contrasts = {
        f"{label.lower()}_vs_good": (healthy.eyeq_quality.isin(("Good", label)), healthy.eyeq_quality.eq(label))
        for label in QUALITY_LEVELS[1:]
    }
    contrasts["team_rejected_vs_retained"] = (healthy.keep.isin((0, 1)), healthy.keep.eq(0))
    contrasts["model_flagged_vs_unflagged_unknown"] = (healthy.eyeq_quality.eq("Unknown"), healthy.p_reject.ge(0.5))
    for contrast, (include, positive) in contrasts.items():
        for result in paired_rankings(healthy.loc[include], positive.loc[include]):
            yield {"contrast": contrast, **result}


def summarize_synthetic(frame):
    # Pair all score shifts to the same eye. For the combined condition also pair to shade-only.
    by_condition = frame.set_index(["image", "score", "condition"]).image_score
    out = frame.copy()
    out["clean_image_score"] = by_condition.reindex(
        pd.MultiIndex.from_arrays([out.image, out.score, np.repeat("clean", len(out))])).to_numpy()
    out["control_image_score"] = by_condition.reindex(
        pd.MultiIndex.from_arrays([out.image, out.score, out.control])).to_numpy()
    out["relative_change"] = (out.image_score - out.clean_image_score) / out.clean_image_score.clip(lower=1e-8)
    out["absolute_relative_change"] = out.relative_change.abs()
    out["relative_to_control"] = ((out.image_score - out.control_image_score)
                                  / out.control_image_score.clip(lower=1e-8))
    out["increased_vs_control"] = np.sign(out.relative_to_control) * 0.5 + 0.5
    summary = out.groupby(["condition", "score"], sort=False).agg(
        eyes=("image", "size"), eyes_with_lesions=("changed_pixels", lambda x: x.gt(0).sum()),
        localizable_eyes=("pixel_auc", "count"), median_image_score=("image_score", "median"),
        median_relative_change=("relative_change", "median"),
        median_absolute_relative_change=("absolute_relative_change", "median"),
        median_relative_to_control=("relative_to_control", "median"),
        paired_increase_fraction=("increased_vs_control", "mean"),
        macro_pixel_auc=("pixel_auc", "mean"), macro_pixel_ap=("pixel_ap", "mean"),
        macro_pixel_prevalence=("pixel_prevalence", "mean"),
        macro_oracle_pixel_auc=("oracle_pixel_auc", "mean"), macro_oracle_pixel_ap=("oracle_pixel_ap", "mean"),
        mean_lesion_map=("lesion_map_mean", "mean"), mean_background_map=("background_map_mean", "mean"),
    ).reset_index()
    return out, summary
