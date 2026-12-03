"""Pinned EyePACS rosters, patient batches and paired RGB preprocessing for supervised V4."""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.inpainting_experiment import PROJECT_ROOT, project_path, sha256_file, write_json
from src.preprocessing import clahe_correction
from src.retinal_restoration_data import IMAGE_SIZE, _read_eye


RUN_ROOT = PROJECT_ROOT / "results/retinal_metric_v3"
CONFIG = PROJECT_ROOT / "configs/retinal_metric_v3.json"
GRADES = (0, 1, 2, 3, 4)
METADATA = ["image", "patient_id", "level", "split"]
VIEWS = ("brightness", "contrast", "gamma", "color_gain")
ARMS = {
    "A": ("raw", "frozen"),
    "B": ("raw", "supcon"),
    "C": ("raw", "supcon"),
    "D": ("raw", "cross_entropy"),
    "B_triplet": ("raw", "triplet"),
    "C_clahe": ("clahe", "supcon"),
}
TUNE_ENCODER = ("C", "D", "C_clahe")
_EYE_NAME = re.compile(r"(\d+)_(left|right)")


def load_config(path=CONFIG):
    return read_json(project_path(path))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use a run name containing only letters, digits, underscores, and hyphens")
    path = RUN_ROOT / name
    if not path.resolve().is_relative_to(PROJECT_ROOT) or path.is_symlink():
        raise ValueError("Run must be a new local subdirectory within the project")
    return path


def read_roster(path, split):
    """Keep only the named permitted roster and derive patient IDs from the eye names."""
    if split not in ("train", "val"):
        raise ValueError("Only archived training and validation memberships are supported")
    rows = []
    with project_path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] != split:
                continue
            match = _EYE_NAME.fullmatch(row["image"])
            if not match or match[1] != row["patient_id"] or int(row["level"]) not in GRADES:
                raise ValueError(f"Invalid permitted {split} metadata for {row['image']}")
            rows.append((row["image"], match[1], int(row["level"]), split))
    frame = pd.DataFrame(rows, columns=METADATA).sort_values("image").reset_index(drop=True)
    if not frame.image.is_unique or not frame.groupby("patient_id").size().eq(2).all():
        raise ValueError(f"Expected two original eyes per patient in the {split} roster")
    return frame


def roster_digest(frame):
    parts = (f"{eye},{patient},{grade}\n" for eye, patient, grade in
             frame.sort_values("image")[METADATA[:3]].itertuples(index=False, name=None))
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def split_patients(frame, size, seed):
    """Split whole patients using their worst eye only for stratification."""
    worst = frame.groupby("patient_id", sort=True)["level"].max()
    _, chosen = train_test_split(worst.index.to_numpy(), test_size=size, random_state=seed, stratify=worst.to_numpy())
    take = frame.patient_id.isin(chosen)
    return frame.loc[~take].reset_index(drop=True), frame.loc[take].reset_index(drop=True)


class PatientBalancedBatches:
    """Cycle grade-specific patient pools and take at most one eye per batch from each patient."""

    def __init__(self, frame, patients_per_grade, seed):
        self.rng = np.random.default_rng(seed)
        self.count = patients_per_grade
        self.eyes = {
            grade: {p: tuple(g.image) for p, g in subset.groupby("patient_id", sort=True)}
            for grade, subset in frame.groupby("level", sort=True)
        }
        if set(self.eyes) != set(GRADES) or min(map(len, self.eyes.values())) < patients_per_grade:
            raise ValueError("Every grade needs enough distinct training patients")
        self.queues = {grade: deque() for grade in GRADES}

    def _patient(self, grade, taken):
        queue = self.queues[grade]
        if not queue:
            queue.extend(self.rng.permutation(list(self.eyes[grade])).tolist())
        for _ in range(len(queue)):
            patient = queue.popleft()
            if patient not in taken:
                return patient
            queue.append(patient)
        # A patient with eyes of different grades can be deferred to the next batch.
        eligible = sorted(self.eyes[grade].keys() - taken)
        if not eligible:
            raise ValueError("Cannot construct a balanced batch with disjoint patients")
        return str(self.rng.choice(eligible))

    def draw(self):
        batch, taken = [], set()
        for grade in self.rng.permutation(GRADES):
            for _ in range(self.count):
                patient = self._patient(grade, taken)
                taken.add(patient)
                eye = str(self.rng.choice(self.eyes[grade][patient]))
                batch.append((eye, patient, int(grade)))
        return [batch[index] for index in self.rng.permutation(len(batch))]


def make_schedule(train, cfg, updates):
    sampler = PatientBalancedBatches(train, cfg["patients_per_grade"], cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 1)
    rows = []
    for step in range(1, updates + 1):
        for slot, (eye, patient, grade) in enumerate(sampler.draw()):
            method = "identity" if rng.random() < cfg["identity_probability"] else str(rng.choice(VIEWS))
            gains = np.ones(3)
            if method == "color_gain":
                gains = rng.uniform(*cfg[method], size=3)
            elif method != "identity":
                gains[0] = rng.uniform(*cfg[method])
            rows.append((step, slot, eye, patient, grade, method, *gains.tolist()))
    return pd.DataFrame(rows, columns=[
        "update", "slot", "image", "patient_id", "level", "augmentation", "value_0", "value_1", "value_2",
    ])


def _uint8_lut(transform):
    return np.rint(np.clip(transform, 0, 1) * 255).astype(np.uint8)


def photometric(rgb, field, method, values):
    if method == "identity":
        return rgb
    axis = np.arange(256, dtype=np.float32) / 255
    gain = values[0]
    if method == "brightness":
        lut = _uint8_lut(axis * gain)
    elif method == "gamma":
        lut = _uint8_lut(axis**gain)
    elif method == "contrast":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pivot = np.median(gray[field]) / 255 if field.any() else np.median(gray) / 255
        lut = _uint8_lut(pivot + gain * (axis - pivot))
    elif method == "color_gain":
        lut = _uint8_lut(axis[:, None, None] * np.asarray(values, dtype=np.float32)[None, None, :])
    else:
        raise ValueError(f"Unknown photometric transform: {method}")
    changed = cv2.LUT(rgb, lut)
    np.copyto(changed, rgb, where=~field[..., None])
    return changed


def preprocessing(rgb, field, mode, cfg):
    if mode == "raw":
        return rgb
    if mode != "clahe":
        raise ValueError(f"Unknown preprocessing: {mode}")
    enhanced = clahe_correction(rgb, cfg["clahe_clip_limit"], tuple(cfg["clahe_tiles"]))
    np.copyto(enhanced, rgb, where=~field[..., None])
    return enhanced


class EyeCache:
    """Access only the derived, lossless crops named in the current run's allowlist."""

    def __init__(self, root):
        cache = root / "cache"
        self.index = {name: index for index, name in enumerate(pd.read_csv(cache / "eyes.csv").image)}
        self.images = np.load(cache / "rgb.npy", mmap_mode="r")
        self.fields = np.load(cache / "fields.npy", mmap_mode="r")
        if len(self.index) != len(self.images) or len(self.index) != len(self.fields):
            raise ValueError("Cache arrays and the permitted eye list disagree")

    def read(self, image):
        index = self.index[image]
        field = np.unpackbits(self.fields[index]).reshape(IMAGE_SIZE, IMAGE_SIZE).astype(bool)
        return self.images[index], field


def _make_cache(root, names, source, workers):
    cache = root / "cache"
    cache.mkdir(exist_ok=False)
    images = np.lib.format.open_memmap(cache / "rgb.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(names), IMAGE_SIZE, IMAGE_SIZE, 3))
    fields = np.lib.format.open_memmap(cache / "fields.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(names), IMAGE_SIZE**2 // 8))

    def read(name):
        rgb, _, field = _read_eye(source, name)
        mask = field.numpy()
        return rgb, np.packbits(mask), int(mask.sum())

    pixels = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(names), 128):
            for index, (rgb, field, count) in enumerate(pool.map(read, names[start:start + 128]), start):
                images[index], fields[index] = rgb, field
                pixels.append(count)
            if len(pixels) % 512 == 0 or len(pixels) == len(names):
                print(f"Prepared lossless 512 px crops: {len(pixels)}/{len(names)} eyes", flush=True)
    images.flush()
    fields.flush()
    pd.DataFrame({"image": names, "field_pixels": pixels}).to_csv(cache / "eyes.csv", index=False)


def _composition(frame):
    return {"eyes": len(frame), "patients": int(frame.patient_id.nunique()),
            "eyes_by_grade": {int(k): int(v) for k, v in Counter(frame.level).items()}}


def prepare_run(config_path, name, *, scope="pilot", updates=None):
    started = perf_counter()
    cfg = load_config(config_path)
    train = read_roster(cfg["manifest"], "train")
    if roster_digest(train) != cfg["archived_train_sha256"]:
        raise ValueError("Permitted training roster differs from the pinned archived membership")
    if scope == "pilot" and (updates is None or updates == cfg["pilot_updates"]):
        updates = cfg["pilot_updates"]
        build, evaluate = split_patients(train, cfg["development_fraction"], cfg["development_seed"])
        _, fit = split_patients(build, cfg["pilot_fit_patients"], cfg["development_seed"] + 1)
    elif scope == "final" and updates is not None and updates > cfg["warmup_updates"]:
        build, fit = train, train
        evaluate = read_roster(cfg["manifest"], "val")
    else:
        raise ValueError("Use the configured pilot updates, or specify an explicit final update budget")
    if set(build.patient_id) & set(evaluate.patient_id) or not set(fit.image) <= set(build.image):
        raise ValueError("Training, fitting, and evaluation patient boundaries are inconsistent")
    schedule = make_schedule(build, cfg, updates)
    names = sorted(set(schedule.image) | set(fit.image) | set(evaluate.image))
    permitted = set(build.image) | set(evaluate.image)
    if not set(names) <= permitted or (scope == "pilot" and not set(names) <= set(train.image)):
        raise ValueError("Cache attempted to access an eye outside the permitted roster")
    root = run_path(name)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "config.json", cfg)
    files = {"optimizer_eyes.csv": build, "fit_eyes.csv": fit, "evaluation_eyes.csv": evaluate,
             "batch_schedule.csv": schedule}
    for filename, frame in files.items():
        frame.to_csv(root / filename, index=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    _make_cache(root, names, project_path(cfg["images"]), cfg["runtime"]["workers"])
    write_json(root / "prepared.json", {
        "scope": scope, "updates": updates, "optimizer": _composition(build), "fit": _composition(fit),
        "evaluation": _composition(evaluate), "archive_memberships_used": sorted(set(build.split) | set(evaluate.split)),
        "cache_eyes": len(names), "training_roster_sha256": roster_digest(train),
        "artifacts": {filename: sha256_file(root / filename) for filename in (*files, "config.json", "cache/eyes.csv")},
        "seconds": perf_counter() - started,
    })
    print(f"Prepared {scope} rosters and scheduled {updates} batches in {root}", flush=True)


def open_run(name):
    root = run_path(name)
    prepared = read_json(root / "prepared.json")
    for filename, expected in prepared["artifacts"].items():
        if sha256_file(root / filename) != expected:
            raise ValueError(f"Prepared experiment input changed: {filename}")
    return root, prepared, read_json(root / "config.json")


def read_frame(root, filename):
    return pd.read_csv(root / filename, dtype={"image": str, "patient_id": str})


def make_inputs(cache, images, mode, cfg, pool, perturbations=None, *, paired=True):
    """Return one view per eye or matched clean/augmented pairs, ordered by input rows."""
    if perturbations is None:
        jobs = zip(images, [("identity", (1.0,))] * len(images))
        paired = False
    else:
        jobs = zip(images, perturbations, strict=True)

    def read(job):
        name, (method, gain) = job
        rgb, field = cache.read(name)
        altered = preprocessing(photometric(rgb, field, method, gain), field, mode, cfg)
        if not paired:
            return (altered,), (field,)
        clean = preprocessing(rgb, field, mode, cfg)
        return (clean, altered), (field, field)

    items = list(pool.map(read, jobs))
    views = np.stack([view for pair, _ in items for view in pair])
    fields = np.stack([field for _, pair in items for field in pair])
    return torch.from_numpy(views).permute(0, 3, 1, 2), torch.from_numpy(fields)
