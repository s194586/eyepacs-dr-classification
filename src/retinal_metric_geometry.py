"""One fixed, matched-budget geometric augmentation comparison."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import pandas as pd
import torch

from scripts.train_retinal_metric import _make_model
from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import GRADES, photometric, read_frame, read_json
from src.retinal_metric_long_data import verify_schedule
from src.retinal_metric_long_training import _advance, batch_stream, checkpoint_directory, read_checkpoint, setup_long_cuda
from src.retinal_metric_representation import PROTOCOL, STUDY, collect, open_study
from src.retinal_metric_representation_eval import paired_change, score_model
from src.retinal_metric_representation_plots import plotting, save


PILOT = "C1200_geo"
UPDATES = 1200
MONITOR = ("pooled768", "projection512", "projection256")


def geometric_schedule(schedule, seed):
    rng = np.random.default_rng(seed + 2)
    return schedule.assign(rotate_ccw_quarters=rng.integers(0, 4, len(schedule)),
                           flip_horizontal=rng.integers(0, 2, len(schedule)))


def rigid_transform(value, quarters, flip):
    value = torch.rot90(value, int(quarters), (-2, -1)) if quarters else value
    return torch.flip(value, (-1,)) if flip else value


def transform_augmented_view(batch, choices):
    rgb, field, labels, patients = batch
    if len(rgb) != 2 * len(choices):
        raise ValueError("A geometric choice is needed for each clean/augmented pair")
    for index, (quarters, flip) in enumerate(choices):
        if quarters or flip:
            second = 2 * index + 1
            rgb[second].copy_(rigid_transform(rgb[second], quarters, flip))
            field[second].copy_(rigid_transform(field[second], quarters, flip))
    return rgb, field, labels, patients


def stream_with_geometry(choices):
    def stream(schedule, cache, cfg, start, stop):
        batches = batch_stream(schedule, cache, cfg, start, stop)
        try:
            for step, batch, begins in batches:
                yield step, transform_augmented_view(batch, choices[step - 1]), begins
        finally:
            batches.close()
    return stream


def _examples(out, cache, choices, cfg):
    chosen = choices.loc[choices.rotate_ccw_quarters.ne(0) | choices.flip_horizontal.ne(0)]
    chosen = chosen.sort_values(["update", "slot"]).drop_duplicates("level").sort_values("level")
    if list(chosen.level) != list(GRADES):
        raise ValueError("Expected a geometric example for each grade")
    with TemporaryDirectory(prefix=".mpl_", dir=out) as temp:
        pyplot = plotting(temp)
        fig, axes = pyplot.subplots(5, 4, figsize=(9.4, 10.4), layout="constrained")
        fig.suptitle("Identical eyes with photometric and rigid augmentation", x=.025, ha="left", weight="bold")
        for index, row in enumerate(chosen.itertuples(index=False)):
            raw, field = cache.read(row.image)
            photo = photometric(raw, field, row.augmentation, (row.value_0, row.value_1, row.value_2))
            geo = rigid_transform(torch.from_numpy(photo.copy()).permute(2, 0, 1),
                                  row.rotate_ccw_quarters, row.flip_horizontal).permute(1, 2, 0).numpy()
            mask = rigid_transform(torch.from_numpy(field), row.rotate_ccw_quarters, row.flip_horizontal).numpy()
            for j, (ax, values, title) in enumerate(zip(
                    axes[index], (raw, photo, geo, mask), ("Raw", "Photometric", "Photometric + rigid", "Transformed FOV"), strict=True)):
                ax.imshow(values, cmap="gray" if j == 3 else None)
                ax.set(xticks=[], yticks=[])
                if index == 0:
                    ax.set_title(title)
                if j == 0:
                    ax.set_ylabel(f"DR{row.level} · {row.image}", fontsize=8)
                if j == 2:
                    ax.set_xlabel(f"{90 * row.rotate_ccw_quarters}° CCW · flip {bool(row.flip_horizontal)}", fontsize=8)
        save(pyplot, fig, out / "geometric_examples.png")
    chosen.to_csv(out / "geometric_example_eyes.csv", index=False)


def _pilot_scores(out, root, cfg, device, protocol):
    _, _, _, fit, dev, _, cache, _ = open_study()
    state_path = checkpoint_directory(root, "C", UPDATES)
    state = read_checkpoint(state_path, "C", protocol)
    model = _make_model(cfg, "supcon", device)
    model.load_state_dict(state["model"], strict=True)
    model.encoder.freeze(5)
    model.eval()
    target = out / "features" / PILOT
    if not target.exists():
        with TemporaryDirectory(prefix=".pending_", dir=target.parent) as temp:
            staging = Path(temp)
            for split, rows in (("fit", fit), ("dev", dev)):
                np.savez(staging / f"{split}.npz", **collect(model, cache, rows, cfg, device))
            write_json(staging / "complete.json", {"protocol": PROTOCOL, "arm": "C", "update": UPDATES,
                                                   "training_protocol": protocol, "fit_eyes": len(fit), "dev_eyes": len(dev),
                                                   "state_sha256": read_json(state_path / "checkpoint.json")["state_sha256"]})
            staging.rename(target)
    if not (out / "scored" / PILOT).exists():
        score_model(out, PILOT, fit, dev, cfg, names=MONITOR)
    frames = {name: read_frame(out / "scored" / name, "predictions.csv") for name in ("C1200", PILOT)}
    paired = []
    for head in ("probe", "centroid"):
        selected = [frame.loc[frame.representation.eq("projection256") & frame["head"].eq(head)].reset_index(drop=True)
                    for frame in frames.values()]
        paired.extend({"reference": "C1200", "variant": PILOT, "representation": "projection256",
                       "head": head, **row} for row in paired_change(
            *selected, cfg["seed"], cfg["runtime"]["bootstrap_draws"]))
    with (root / "paired_development.csv").open("x", encoding="utf-8", newline="") as file:
        pd.DataFrame(paired).to_csv(file, index=False)
    write_json(root / "complete.json", {"updates": UPDATES, "views": UPDATES * 40, "checkpoint_sha256":
                                        read_json(state_path / "checkpoint.json")["state_sha256"]})


def geometry_pilot(out, *, resume=False):
    if not all((out / item / "complete.json").is_file() for item in ("summary", "centered_probe", "features/C1200")):
        raise ValueError("Complete the frozen analysis before the matched geometric pilot")
    settings, cfg, train, _, _, schedule, cache, _ = open_study()
    schedule = schedule.loc[schedule["update"].le(UPDATES)]
    verify_schedule(schedule, train, UPDATES, 40)
    allowed = set(train.image)
    cache.index = {image: cache.index[image] for image in allowed}
    choices = geometric_schedule(schedule, cfg["seed"])
    settings = {**settings, "evaluate_at": []}  # Preserve the original 10,000-step scheduler horizon.
    root = out / "geometry_pilot"
    root.mkdir(exist_ok=resume)
    with FileLock(root / ".training.lock", timeout=0):
        if (root / "complete.json").is_file():
            print(f"Matched pilot already complete in {root}", flush=True)
            return
        plan = root / "geometric_schedule.csv"
        if not resume:
            choices.to_csv(plan, index=False)
            write_json(root / "protocol.json", {"source_protocol": PROTOCOL, "settings": settings,
                                                "source_checkpoint": cfg["checkpoint_sha256"], "target_updates": UPDATES,
                                                "source_batch_schedule": sha256_file(STUDY / "batch_schedule.csv"),
                                                "geometry_sha256": sha256_file(plan), "geometry_seed": cfg["seed"] + 2,
                                                "scope": "inner train/development", "comparison": "same C1200 patients and photometric views",
                                                "decision": "macro F1 improvement at least 0.01, positive paired 95% lower bound, DR0/DR1 AUC drop at most 0.02"})
        saved = read_json(root / "protocol.json")
        if (saved["geometry_sha256"] != sha256_file(plan) or saved["source_protocol"] != PROTOCOL
                or saved["settings"] != settings):
            raise ValueError("Geometric pilot inputs changed")
        if not (root / "geometric_examples.png").exists():
            _examples(root, cache, choices, cfg)
        device = setup_long_cuda(cfg)
        protocol = sha256_file(root / "protocol.json")
        transform = choices[["rotate_ccw_quarters", "flip_horizontal"]].to_numpy().reshape(UPDATES, 20, 2)
        _advance(root, "C", UPDATES, settings, cfg, train, None, None, schedule, cache, protocol, device,
                 stream=stream_with_geometry(transform))
        _pilot_scores(out, root, cfg, device, protocol)
