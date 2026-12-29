"""The original V11 512-pixel retinal crop and field-of-view mask."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
import numpy as np
from scipy import ndimage
import torch

from src.preprocessing import crop_black_border, load_rgb_image, resize_image


def preprocess(path):
    rgb = resize_image(crop_black_border(load_rgb_image(path), threshold=10, margin=.02), 512)
    bright = rgb.max(axis=2) > 5.1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=4)
    if count <= 1:
        return rgb, bright
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return rgb, ndimage.binary_fill_holes(labels == largest)


def tensors(rgb, field, device):
    pixels = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(0, 3, 1, 2).float().div_(255)
    return pixels.contiguous(memory_format=torch.channels_last), torch.from_numpy(np.ascontiguousarray(field)).to(device)


def batch_inputs(paths, device):
    rgb, field = zip(*(preprocess(p) for p in paths), strict=True)
    return tensors(np.stack(rgb), np.stack(field), device)


def sample_schedule(frame, grade_counts, updates, seed):
    rng = np.random.default_rng(seed)
    labels, patients = frame.level.to_numpy(), frame.patient_id.to_numpy()
    pools = [np.flatnonzero(labels == g) for g in range(5)]
    orders = [rng.permutation(pool) for pool in pools]
    offsets = [0] * 5
    batches = []
    for _ in range(updates):
        batch, seen = [], set()
        for g, count in enumerate(grade_counts):
            if count > 0 and not len(pools[g]):
                raise ValueError(f'No fitting eyes for grade {g}')
            accepted = attempts = 0
            while accepted < count:
                if attempts > 2 * len(pools[g]):
                    raise ValueError(f'Insufficient distinct patients in grade {g} for this batch')
                if offsets[g] == len(orders[g]):
                    orders[g], offsets[g] = rng.permutation(pools[g]), 0
                i = orders[g][offsets[g]]
                offsets[g] += 1
                attempts += 1
                if patients[i] not in seen:
                    batch.append(i)
                    seen.add(patients[i])
                    accepted += 1
        batches.append(rng.permutation(batch))
    return np.asarray(batches)


def cohorts(directory, historical=False):
    """Only these two named development manifests are eligible."""
    from .model import verified

    hashes = {
        "fit": "c23af5097e3df56e62cfd02e3a44ff551fd6820296a2fdb53864d30f8b1d723c",
        "selection": "b1fcae7c7c6e2eae8ff6d4ada8a4876b87dd09730fffc46cb066819140d53a9c",
    }
    frames = {}
    for role, expected in hashes.items():
        path = Path(directory) / (role + ".csv")
        if historical:
            verified(path, expected)
        frame = pd.read_csv(path, dtype={"image": str, "patient_id": str},
                            usecols=["image", "patient_id", "level", "split"])
        if (frame.empty or frame.isna().any().any() or frame.image.duplicated().any()
                or not frame.split.eq("train").all() or set(frame.level) != set(range(5))
                or not frame.image.str.fullmatch(r"[0-9]+_(left|right)").all()
                or not frame.image.str.split("_").str[0].eq(frame.patient_id).all()
                or not frame.groupby("patient_id").size().eq(2).all()):
            raise ValueError(f"Invalid paired development roster: {role}")
        frame["level"] = frame.level.astype(np.int64)
        frames[role] = frame
    if set(frames["fit"].patient_id) & set(frames["selection"].patient_id):
        raise ValueError("Overlapping patients")
    return frames


def batches(paths, plan, device):
    """Respect caller order and never scan a directory for images."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        for indices in plan:
            pixels, masks = zip(*pool.map(preprocess, [paths[i] for i in indices]), strict=True)
            if not all(mask.any() for mask in masks):
                raise ValueError("Empty field of view")
            yield tensors(np.stack(pixels), np.stack(masks), device)


def paths_for(frame, root):
    paths = [Path(root) / f"{name}.jpeg" for name in frame.image]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError("Missing or linked JPEG")
    return paths


@torch.inference_mode()
def collect(net, paths, device):
    if not paths:
        raise ValueError("No inputs")
    plan = [range(i, min(i + 5, len(paths))) for i in range(0, len(paths), 5)]
    rows = []
    net.eval()
    for pixels, masks in batches(paths, plan, device):
        d, _, logits = net(pixels, masks)
        rows.append((d.cpu().numpy(), logits.cpu().numpy()))
    result = tuple(np.concatenate(a) for a in zip(*rows, strict=True))
    if not all(np.isfinite(a).all() for a in result):
        raise ValueError("Nonfinite network output")
    return result
