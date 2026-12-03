"""Frozen descriptors and data boundaries for the V4 representation study."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from scripts.train_retinal_metric import _make_model
from src.inpainting_experiment import PROJECT_ROOT, sha256_file, write_json
from src.retinal_metric_data import make_inputs, read_json
from src.retinal_metric_long_data import ARMS, ROOT as LONG_ROOT, open_prepared
from src.retinal_metric_long_training import checkpoint_directory, read_checkpoint, setup_long_cuda
from src.retinal_metric_model import pooled_descriptor


STUDY = LONG_ROOT / "v4_long_20261201_233745_842"
PROTOCOL = "c7470a45cd049d7bbfb3476d999f8736929361581820d9ef36941ccc5acdf001"
ROOT = PROJECT_ROOT / "results/retinal_metric_representation"
MILESTONES = (1200, 3000, 6000, 10000)
MODELS = ("A", *(f"{arm}{update}" for arm in ARMS for update in MILESTONES))
DESCRIPTORS = {
    "pooled768": ("pooled768",),
    "multiscale1024": ("pooled768", "b4_mean"),
    "spatial1536": ("pooled768", "b4_mean", "b3_quadrants"),
    "spatial2048": ("pooled768", "b4_mean", "b3_quadrants", "b5_radial"),
    "projection512": ("projection512",),
    "projection256": ("projection256",),
}
DIMENSIONS = {name: int(re.search(r"\d+$", name).group()) for name in (*DESCRIPTORS, "pca256")}


def run_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid representation run name")
    out = ROOT / name
    if not out.resolve().is_relative_to(ROOT.resolve()) or out.is_symlink():
        raise ValueError("Expected a fresh local representation run")
    return out


def open_study():
    if sha256_file(STUDY / "prepared.json") != PROTOCOL:
        raise ValueError("The inner development protocol does not match the saved V4 Long study")
    return open_prepared(STUDY)


def restore_model(key, cfg, device):
    if key not in MODELS:
        raise ValueError(f"Unknown frozen checkpoint {key}")
    arm = key[0]
    model = _make_model(cfg, ARMS.get(arm, "frozen"), device)
    if key == "A":
        provenance = {"arm": "A", "update": 0, "state_sha256": cfg["checkpoint_sha256"]}
    else:
        step = int(key[1:])
        path = checkpoint_directory(STUDY, arm, step)
        state = read_checkpoint(path, arm, PROTOCOL)
        if state["update"] != step or state["source_checkpoint_sha256"] != cfg["checkpoint_sha256"]:
            raise ValueError(f"Unexpected checkpoint lineage for {key}")
        model.load_state_dict(state["model"], strict=True)
        provenance = {"arm": arm, "update": step, "state_sha256": read_json(path / "checkpoint.json")["state_sha256"]}
    model.encoder.freeze(5)
    return model.eval(), provenance


def _mask(features, field, coverage):
    return F.adaptive_avg_pool2d(field[:, None].float(), features.shape[-2:]).ge(coverage)


def _mean(features, valid):
    return (features.float().masked_fill(~valid, 0).sum(dim=(-2, -1))
            / valid.sum(dim=(-2, -1)).clamp_min(1))


def spatial_blocks(b3, b4, b5, field, cfg):
    """Append distinct channel means from a new scale and fixed FOV regions."""
    coverage = cfg["mask_coverage"]
    valid3, valid4, valid5 = (_mask(features, field, coverage) for features in (b3, b4, b5))
    height, width = b3.shape[-2:]
    quadrants = [_mean(b3[..., i:i + height // 2, j:j + width // 2],
                       valid3[..., i:i + height // 2, j:j + width // 2])
                 for i in (0, height // 2) for j in (0, width // 2)]
    h5, w5 = b5.shape[-2:]
    y = (2 * torch.arange(h5, device=b5.device) + 1) / h5 - 1
    x = (2 * torch.arange(w5, device=b5.device) + 1) / w5 - 1
    inner = y[:, None].square() + x.square() <= .25
    return {"b4_mean": _mean(b4, valid4), "b3_quadrants": torch.cat(quadrants, dim=1),
            "b5_radial": torch.cat((_mean(b5, valid5 & inner), _mean(b5, valid5 & ~inner)), dim=1)}


@torch.inference_mode()
def collect(model, cache, frame, cfg, device, *, frozen_reference=False, extended=True, perturb=None):
    rows = frame.image.tolist()
    chunk = cfg["runtime"]["evaluation_batch"]
    starts = range(0, len(rows), chunk)
    output = {}
    intermediate = model.projection[:3] if extended and not frozen_reference else None
    with ThreadPoolExecutor(cfg["runtime"]["workers"]) as pool, ThreadPoolExecutor(1) as prefetch:
        def submit(start):
            eyes = rows[start:start + chunk]
            transforms = [perturb] * len(eyes) if perturb is not None else None
            return prefetch.submit(make_inputs, cache, eyes, "raw", cfg, pool, transforms, paired=False)

        pending = submit(0)
        for start in starts:
            rgb, field = pending.result()
            if start + chunk < len(rows):
                pending = submit(start + chunk)
            pixels = rgb.to(device, non_blocking=True).float().div_(255)
            field = field.to(device, non_blocking=True)
            if extended:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    _, _, b3, b4, b5 = model.encoder(pixels, capture_all=True)
                pooled = pooled_descriptor((b3, b5), field, cfg)
                values = {"pooled768": pooled, **spatial_blocks(b3, b4, b5, field, cfg)}
                if intermediate is not None:
                    middle = intermediate(pooled)
                    final = model.projection[-1](middle)
                    values.update(projection512=middle, projection256=F.normalize(final.float(), dim=1, eps=1e-8))
            else:
                pooled = model.descriptor(pixels, field)
                values = {"pooled768": pooled}
                if not frozen_reference:
                    unit, raw = model.embed(pooled)
                    values.update(projection256=unit, projection256_norm=raw.norm(dim=1))
            for name, value in values.items():
                output.setdefault(name, []).append(value.cpu().numpy())
    result = {name: np.concatenate(chunks) for name, chunks in output.items()}
    if not all(np.isfinite(values).all() for values in result.values()):
        raise FloatingPointError("At least one frozen descriptor contains nonfinite features")
    return result


def descriptor(blocks, name):
    keys = DESCRIPTORS[name]
    return blocks[keys[0]] if len(keys) == 1 else np.concatenate([blocks[key] for key in keys], axis=1)


def extract(out, keys=MODELS):
    _, cfg, _, fit, dev, _, cache, protocol = open_study()
    base = out / "features"
    base.mkdir(parents=True, exist_ok=True)
    device = setup_long_cuda(cfg)
    for key in keys:
        destination = base / key
        if destination.exists():
            raise FileExistsError(destination)
        gc.collect()
        torch.cuda.empty_cache()
        model, provenance = restore_model(key, cfg, device)
        with TemporaryDirectory(prefix=".pending_", dir=base) as temp:
            staging = Path(temp)
            for split, frame in (("fit", fit), ("dev", dev)):
                values = collect(model, cache, frame, cfg, device, frozen_reference=key == "A")
                np.savez(staging / f"{split}.npz", **values)
                print(f"{key} {split}: extracted {len(frame)} permitted eyes", flush=True)
            write_json(staging / "complete.json", {**provenance, "protocol": protocol, "fit_eyes": len(fit),
                                                   "dev_eyes": len(dev), "dimensions": DIMENSIONS})
            staging.rename(destination)
        del model
