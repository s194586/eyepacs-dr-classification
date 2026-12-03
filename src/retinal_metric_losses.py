"""Patient-aware supervised contrastive and semi-hard triplet objectives."""

import torch
from torch.nn import functional as F


def supervised_contrastive(embedding, labels, temperature):
    """Mean positive log-probability per anchor with all other views as candidates."""
    if embedding.ndim != 2 or labels.shape != (len(embedding),) or temperature <= 0:
        raise ValueError("Expected NxD embeddings, N grades, and a positive temperature")
    self_mask = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_mask
    counts = positives.sum(dim=1)
    eligible = counts > 0
    if not eligible.any():
        raise ValueError("Supervised contrastive loss requires at least one pair of same-grade views")
    vectors = embedding.float()
    logits = (vectors @ vectors.T) / temperature
    normalizer = logits.masked_fill(self_mask, -torch.inf).logsumexp(dim=1)
    log_probability = logits - normalizer[:, None]
    means = log_probability.masked_fill(~positives, 0).sum(dim=1) / counts.clamp_min(1)
    return -means[eligible].mean()


def semi_hard_triplet(embedding, labels, patients, margin):
    """Average over cross-patient positives, with zero loss for pairs without a semi-hard negative."""
    if margin <= 0:
        raise ValueError("Triplet margin must be positive")
    vectors = embedding.float()
    distances = (2 - 2 * (vectors @ vectors.T)).clamp(0, 4)
    same_grade = labels[:, None].eq(labels[None, :])
    different_patient = patients[:, None].ne(patients[None, :])
    positive = same_grade & different_patient
    negative = ~same_grade & different_patient
    ap, an = distances[:, :, None], distances[:, None, :]
    eligible = positive[:, :, None] & negative[:, None, :] & (an > ap) & (an < ap + margin)
    nearest = an.masked_fill(~eligible, torch.inf).amin(dim=2)
    loss = F.relu(distances - nearest + margin)
    count = positive.sum().clamp_min(1)
    return loss.sum() / count, torch.isfinite(nearest).sum() / count
