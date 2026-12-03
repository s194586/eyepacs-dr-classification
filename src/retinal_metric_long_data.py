"""Use the existing inner patient partition and verified, read-only canonical RGB crops."""

from __future__ import annotations

from math import lcm
from pathlib import Path
import re

import numpy as np
import pandas as pd

from src.inpainting_experiment import PROJECT_ROOT, sha256_file, write_json
from src.retinal_metric_data import (
    GRADES, EyeCache, load_config, make_schedule, open_run, read_frame, read_json,
    roster_digest, run_path as archived_run_path,
)
from src.retinal_restoration_data import IMAGE_SIZE


ROOT = PROJECT_ROOT / "results/retinal_metric_long"
CONFIG = PROJECT_ROOT / "configs/retinal_metric_long.json"
BATCH_VIEWS = (20, 40, 60)
ROSTERS = ("optimizer_eyes.csv", "fit_eyes.csv", "evaluation_eyes.csv")
ARMS = {"C": "supcon", "D": "cross_entropy"}


def new_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Use a fresh run name made of letters, digits, underscores, and hyphens")
    root = ROOT / name
    if not root.resolve().is_relative_to(PROJECT_ROOT) or root.is_symlink():
        raise ValueError("Run must resolve inside the project")
    return root


def validate_settings(settings):
    updates, head_only = settings["updates"], settings["head_only_updates"]
    milestones, schedule, early = settings["evaluate_at"], settings["schedule"], settings["early_stopping"]
    if (settings["views_per_batch"] not in BATCH_VIEWS or not 1 <= updates <= 999999
            or not 0 <= head_only < updates or settings["checkpoint_every"] < 1 or settings["monitor_every"] < 1
            or milestones != sorted(set(milestones)) or any(not 1 <= step <= updates for step in milestones)):
        raise ValueError("Invalid batch size, update budget, warm-up, checkpoint interval, or milestones")
    if (not all(np.isfinite(settings[key]) and settings[key] > 0 for key in ("head_lr", "encoder_lr", "temperature"))
            or not 0 <= settings["loss_ema_decay"] < 1 or settings["min_cuda_headroom_gib"] < 0
            or schedule["kind"] not in ("constant", "cosine") or not 0 < schedule["floor_ratio"] <= 1
            or (schedule["kind"] == "cosine" and not head_only <= schedule["decay_start"] < updates)
            or early["patience"] < 0 or early["min_update"] < 0 or early["min_delta"] < 0
            or (early["patience"] and not milestones)):
        raise ValueError("Invalid learning-rate schedule or early-stopping settings")


def settings_and_config(path):
    settings = load_config(path)
    validate_settings(settings)
    cfg = load_config(settings["base_config"])
    cfg.update(head_lr=settings["head_lr"], encoder_lr=settings["encoder_lr"],
               temperature=settings["temperature"], warmup_updates=settings["head_only_updates"],
               patients_per_grade=settings["views_per_batch"] // 10)
    return settings, cfg


def inner_partition(settings, cfg):
    split_root, info, split_cfg = open_run(settings["partition_run"])
    if (info["scope"] != "pilot" or info["archive_memberships_used"] != ["train"]
            or split_cfg["checkpoint_sha256"] != cfg["checkpoint_sha256"]):
        raise ValueError("Expected the existing inner development split for the pinned V3 checkpoint")
    train, fit, dev = (read_frame(split_root, name) for name in ROSTERS)
    archive = pd.concat((train, dev), ignore_index=True)
    if (roster_digest(archive) != cfg["archived_train_sha256"]
            or not all(frame.split.eq("train").all() and frame.image.is_unique for frame in (train, fit, dev))
            or set(train.patient_id) & set(dev.patient_id) or not set(fit.image) <= set(train.image)
            or not fit.set_index("image").equals(train.set_index("image").loc[fit.image])):
        raise ValueError("The inner development split does not match the permitted original training roster")
    return train, fit, dev


def _cache_fingerprint(root):
    files = ("rgb.npy", "fields.npy")
    return {"eyes_sha256": sha256_file(root / "cache/eyes.csv"),
            **{name: {"size": (root / "cache" / name).stat().st_size,
                      "mtime_ns": (root / "cache" / name).stat().st_mtime_ns} for name in files}}


def permitted_cache(settings, cfg, allowed, expected=None, *, crosscheck=False):
    """Map old arrays read-only, exposing only IDs from the two inner training memberships."""
    root = archived_run_path(settings["cache_run"])
    info, source_cfg = read_json(root / "prepared.json"), read_json(root / "config.json")
    fingerprint = _cache_fingerprint(root)
    if (info["training_roster_sha256"] != cfg["archived_train_sha256"] or cfg["images"] != source_cfg["images"]
            or fingerprint["eyes_sha256"] != info["artifacts"]["cache/eyes.csv"]
            or (expected is not None and fingerprint != expected)):
        raise ValueError("The existing canonical cache fails its provenance check")
    cache = EyeCache(root)
    if (cache.images.shape != (len(cache.index), IMAGE_SIZE, IMAGE_SIZE, 3)
            or cache.fields.shape != (len(cache.index), IMAGE_SIZE**2 // 8)
            or cache.images.dtype != np.uint8 or cache.fields.dtype != np.uint8
            or not allowed <= cache.index.keys()):
        raise ValueError("The canonical cache does not cover the permitted EyePACS roster")
    cache.index = {name: cache.index[name] for name in allowed}
    if crosscheck:
        old = EyeCache(archived_run_path(settings["partition_run"]))
        common = sorted(allowed & old.index.keys())
        if not common:
            raise ValueError("Expected shared training crops in the two existing caches")
        for index in np.linspace(0, len(common) - 1, 16, dtype=int):
            name = common[index]
            if not all(np.array_equal(a, b) for a, b in zip(cache.read(name), old.read(name), strict=True)):
                raise ValueError(f"Existing crop caches differ on permitted eye {name}")
    return cache, fingerprint


def nested_schedules(train, cfg, sizes, view_budget):
    """Keep the same ordered eyes and transforms while changing logical batch boundaries."""
    common_views = lcm(*sizes)
    if view_budget <= 0 or view_budget % common_views:
        raise ValueError("Choose a view budget divisible by every compared batch size")
    common = make_schedule(train, {**cfg, "patients_per_grade": common_views // 10}, view_budget // common_views)
    rank = common.groupby(["update", "level"], sort=False).cumcount()
    common = common.assign(grade_draw=rank).sort_values(["update", "grade_draw", "level"], kind="stable")
    common = common.drop(columns="grade_draw").reset_index(drop=True)
    position = np.arange(len(common))
    return {views: common.assign(update=position // (views // 2) + 1, slot=position % (views // 2))
            for views in sizes}


def verify_schedule(schedule, train, updates, views):
    true = train.set_index("image")
    eyes = views // 2
    if (len(schedule) != updates * eyes
            or not np.array_equal(schedule["update"], np.repeat(np.arange(1, updates + 1), eyes))
            or not np.array_equal(schedule.slot, np.tile(np.arange(eyes), updates))
            or not schedule.image.isin(true.index).all()
            or not np.array_equal(schedule.level, true.loc[schedule.image, "level"])
            or not np.array_equal(schedule.patient_id, true.loc[schedule.image, "patient_id"])
            or schedule.duplicated(["update", "patient_id"]).any()):
        raise ValueError("Batch schedule violates the prepared patient or update roster")
    counts = schedule.groupby(["update", "level"]).size().unstack(fill_value=0)
    if tuple(counts.columns) != GRADES or not counts.eq(views // 10).all().all():
        raise ValueError("Every batch must include the same number of distinct patients per grade")


def prepare(root, settings, cfg, train, fit, dev, cache_stamp, schedule=None):
    validate_settings(settings)
    if schedule is None:
        schedule = make_schedule(train, cfg, settings["updates"])
    verify_schedule(schedule, train, settings["updates"], settings["views_per_batch"])
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "settings.json", settings)
    write_json(root / "config.json", cfg)
    for name, frame in zip((*ROSTERS, "batch_schedule.csv"), (train, fit, dev, schedule), strict=True):
        frame.to_csv(root / name, index=False)
    write_json(root / "prepared.json", {
        "scope": "archived train only",
        "optimizer_eyes": len(train), "fit_eyes": len(fit), "development_eyes": len(dev),
        "development_v3_eligible_dr0": int(dev.level.eq(0).sum()), "cache": cache_stamp,
        "artifacts": {name: sha256_file(root / name) for name in
                      (*ROSTERS, "batch_schedule.csv", "settings.json", "config.json")},
    })


def open_prepared(root):
    prepared = read_json(root / "prepared.json")
    if prepared["scope"] != "archived train only" or any(
        sha256_file(root / path) != digest for path, digest in prepared["artifacts"].items()
    ):
        raise ValueError("Prepared development experiment inputs changed")
    settings, cfg = read_json(root / "settings.json"), read_json(root / "config.json")
    validate_settings(settings)
    train, fit, dev = (read_frame(root, name) for name in ROSTERS)
    for new, old in zip((train, fit, dev), inner_partition(settings, cfg), strict=True):
        if not new.equals(old):
            raise ValueError("Prepared cohort differs from the original inner development protocol")
    schedule = read_frame(root, "batch_schedule.csv")
    verify_schedule(schedule, train, settings["updates"], settings["views_per_batch"])
    cache, _ = permitted_cache(settings, cfg, set(train.image) | set(dev.image), prepared["cache"])
    return settings, cfg, train, fit, dev, schedule, cache, sha256_file(root / "prepared.json")
