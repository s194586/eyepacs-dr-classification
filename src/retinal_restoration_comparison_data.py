"""Cached DR0 eyes and one immutable corruption/order schedule for the capacity study."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
import torch

from src.inpainting_dataset import sample_seed
from src.inpainting_experiment import bounded_subset
from src.retinal_restoration_corruption import FAMILIES, MATCHED, corrupt_fundus
from src.retinal_restoration_data import (
    DEFAULT_IMAGES, DEFAULT_MANIFEST, GENERALIZATION_SEED, IMAGE_SIZE, MATCHED_SEED, _read_eye, load_protocol,
)


SEED = 42
VALIDATION_SELECTION_SEED = 42500
TRAIN_EYES, VALIDATION_EYES = 2000, 256
EPOCHS, BATCH_SIZE = 10, 4
CLEAN_PROBABILITY = 0.20
PROFILES = ("clean", *FAMILIES)


@dataclass(frozen=True)
class EyeCache:
    frame: pd.DataFrame
    images: tuple[str, ...]
    original: np.ndarray
    field: np.ndarray


@dataclass(frozen=True)
class Edit:
    indices: np.ndarray
    pixels: np.ndarray
    requested_family: str
    donor: str | None


@dataclass(frozen=True)
class EpochPlan:
    order: np.ndarray
    edits: tuple[Edit, ...]
    digest: str


def cohorts() -> tuple[pd.DataFrame, pd.DataFrame]:
    train, validation = load_protocol(DEFAULT_MANIFEST)
    train = bounded_subset(train, TRAIN_EYES, SEED)
    healthy = validation.loc[validation.level.eq(0)]
    validation = healthy.sample(frac=1, random_state=VALIDATION_SELECTION_SEED).drop_duplicates("patient_id")
    validation = validation.head(VALIDATION_EYES).sort_values("image").reset_index(drop=True)
    if len(train) != TRAIN_EYES or len(validation) != VALIDATION_EYES:
        raise ValueError("The archived split does not contain the requested healthy cohorts")
    if set(train.patient_id) & set(validation.patient_id) or validation.patient_id.nunique() != VALIDATION_EYES:
        raise ValueError("Validation must have one eye per patient and be disjoint from training")
    if not (train.level.eq(0).all() and train.split.eq("train").all()
            and validation.level.eq(0).all() and validation.split.eq("val").all()):
        raise ValueError("The comparison uses only DR0 training and validation eyes")
    return train, validation


def load_cache(frame: pd.DataFrame, workers: int) -> EyeCache:
    images = tuple(frame.image)
    original = np.empty((len(frame), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    field = np.empty(original.shape[:-1], dtype=bool)

    def load(index):
        rgb, _, valid = _read_eye(DEFAULT_IMAGES, images[index])
        original[index] = rgb
        field[index] = valid.numpy()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(load, range(len(images))):
            pass
    original.flags.writeable = field.flags.writeable = False
    return EyeCache(frame, images, original, field)


def _edit(cache, index, family, seed, epoch, donors, clean_probability):
    rng = np.random.default_rng(sample_seed(seed, cache.images[index], epoch))
    # Match RestorationDataset's RNG draw, including the zero-probability validation branch.
    if family != "clean" and rng.random() < clean_probability:
        family = "clean"
    donor, donor_name = None, None
    if family == "fundus_texture" and cache.field[index].any():
        source = int(rng.integers(len(donors.images)))
        donor = donors.original[source], donors.field[source]
        donor_name = donors.images[source]
    result = corrupt_fundus(cache.original[index], cache.field[index], family, rng, MATCHED, donor)
    indices = np.flatnonzero(result.mask).astype(np.int32)
    pixels = result.corrupted.reshape(-1, 3)[indices]
    if not cache.field[index].ravel()[indices].all():
        raise ValueError("Corruption escaped the retinal field")
    indices.flags.writeable = pixels.flags.writeable = False
    return Edit(indices, pixels, family, donor_name)


def edit_digest(edits, order) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(order, dtype="<i4").tobytes())
    for index in order:
        edit = edits[index]
        digest.update(len(edit.indices).to_bytes(4, "little"))
        digest.update(edit.indices.astype("<i4", copy=False).tobytes())
        digest.update(edit.pixels.tobytes())
        digest.update(f"{edit.requested_family}/{edit.donor}\n".encode())
    return digest.hexdigest()


def make_training_schedule(cache, workers):
    generator = torch.Generator().manual_seed(SEED)
    plans = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for epoch in range(EPOCHS):
            edits = tuple(pool.map(lambda i: _edit(cache, i, "perlin", SEED, epoch, None, CLEAN_PROBABILITY),
                                   range(len(cache.images))))
            order = torch.randperm(len(cache.images), generator=generator).numpy()
            order.flags.writeable = False
            plans.append(EpochPlan(order, edits, edit_digest(edits, order)))
            clean = sum(edit.requested_family == "clean" for edit in edits)
            print(f"Frozen epoch {epoch + 1:02d} schedule, {clean} clean draws", flush=True)
    return tuple(plans)


def make_validation_schedule(validation, train, workers):
    pairs = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for family in PROFILES:
            seed = MATCHED_SEED if family in ("clean", "perlin") else GENERALIZATION_SEED
            pairs[family] = tuple(pool.map(lambda i: _edit(validation, i, family, seed, 0, train, 0),
                                          range(len(validation.images))))
    return pairs


def schedule_table(cache, plans):
    return pd.DataFrame({"epoch": epoch, "position": pos + 1, "batch": pos // BATCH_SIZE + 1,
                         "image": cache.images[index], "draw": plan.edits[index].requested_family,
                         "changed_pixels": len(plan.edits[index].indices)}
                        for epoch, plan in enumerate(plans, 1) for pos, index in enumerate(plan.order))


def validation_table(cache, pairs):
    return pd.DataFrame({"profile": family, "image": name, "donor_train_eye": edits[index].donor,
                         "field_pixels": int(cache.field[index].sum()), "changed_pixels": len(edits[index].indices)}
                        for family, edits in pairs.items() for index, name in enumerate(cache.images))


def cache_digest(cache) -> str:
    digest = hashlib.sha256()
    digest.update(cache.frame[["image", "patient_id", "split", "level"]].to_csv(index=False).encode())
    digest.update(memoryview(cache.original))
    digest.update(memoryview(cache.field))
    return digest.hexdigest()


def batch_arrays(cache, edits, indices):
    original = cache.original[indices]
    observed = original.copy()
    field = cache.field[indices]
    mask = np.zeros(field.shape, dtype=bool)
    for row, index in enumerate(indices):
        edit = edits[index]
        observed[row].reshape(-1, 3)[edit.indices] = edit.pixels
        mask[row].ravel()[edit.indices] = True
    return original, observed, field, mask


def gpu_batch(arrays, device):
    original, observed, field, mask = arrays

    def rgb(values):
        nchw = np.ascontiguousarray(values.transpose(0, 3, 1, 2))
        return torch.from_numpy(nchw).to(device).float().div_(255)

    return {"original": rgb(original), "observed": rgb(observed),
            "field": torch.from_numpy(field).to(device), "mask": torch.from_numpy(mask).to(device)}
