"""Prepare and train the selected V4 checkpoints. All readout fitting uses archived training only."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_retinal_metric import _make_model
from src.inpainting_experiment import PROJECT_ROOT, sha256_file, write_json
from src.retinal_metric_data import make_schedule, read_frame, read_json, roster_digest
from src.retinal_metric_locked_readouts import READOUTS, UMAP_VERSION, fit_representation, fitted_artifacts, setup_umap
from src.retinal_metric_long_data import ARMS, permitted_cache, verify_schedule
from src.retinal_metric_long_training import _advance, checkpoint_directory, read_checkpoint, setup_long_cuda
from src.retinal_metric_representation import PROTOCOL, collect, open_study


ROOT = PROJECT_ROOT / "results/retinal_metric_locked"
TARGETS = (("C", 1200), ("D", 1200), ("D", 6000))
EXPLORATORY = ("C", 10000)


def run_path(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid run name")
    out = ROOT / name
    if out.is_symlink() or not out.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Expected a local locked run")
    return out


def model_key(arm, step):
    return "A" if arm == "A" else f"{arm}{step}"


def targets_for(exploratory):
    return (*TARGETS, EXPLORATORY) if exploratory else TARGETS


def commit_receipt(path, contents):
    with TemporaryDirectory(prefix=".pending_", dir=path.parent) as temp:
        candidate = Path(temp) / path.name
        write_json(candidate, contents)
        if path.exists():
            raise FileExistsError(path)
        candidate.rename(path)


def final_inputs():
    settings, cfg, train, _, dev, _, _, _ = open_study()
    roster = pd.concat((train, dev), ignore_index=True).sort_values("image").reset_index(drop=True)
    if (len(roster) != 24588 or not roster.image.is_unique or not roster.split.eq("train").all()
            or roster_digest(roster) != cfg["archived_train_sha256"]):
        raise ValueError("The complete original training roster differs from its pinned digest")
    return {**settings, "evaluate_at": []}, cfg, roster


def prepare(out, *, include_exploratory=False):
    settings, cfg, roster = final_inputs()
    targets = targets_for(include_exploratory)
    last = max(step for _, step in targets)
    schedule = make_schedule(roster, cfg, last)
    verify_schedule(schedule, roster, last, settings["views_per_batch"])
    _, stamp = permitted_cache(settings, cfg, set(roster.image), crosscheck=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pending_", dir=out.parent) as temp:
        staging = Path(temp)
        roster.to_csv(staging / "training_eyes.csv", index=False)
        schedule.to_csv(staging / "batch_schedule.csv", index=False)
        files = ("training_eyes.csv", "batch_schedule.csv")
        write_json(staging / "prepared.json", {"development_protocol": PROTOCOL, "settings": settings,
                                               "source_checkpoint": cfg["checkpoint_sha256"], "targets": targets,
                                               "archived_training_eyes": len(roster), "scope": "archived train only",
                                               "augmentation": "photometric_only", "include_exploratory_c10000": include_exploratory,
                                               "cache": stamp,
                                               "artifacts": {name: sha256_file(staging / name) for name in files}})
        if out.exists():
            raise FileExistsError(out)
        staging.rename(out)
    print(f"Prepared training-only roster and schedule in {out}", flush=True)


def prepared_inputs(out):
    path = out / "prepared.json"
    protocol = read_json(path)
    settings, cfg, roster = final_inputs()
    exploratory = protocol.get("include_exploratory_c10000", False)
    targets = targets_for(exploratory)
    if (protocol["development_protocol"] != PROTOCOL or protocol["settings"] != settings
            or protocol["source_checkpoint"] != cfg["checkpoint_sha256"] or protocol["scope"] != "archived train only"
            or type(exploratory) is not bool or tuple(map(tuple, protocol["targets"])) != targets
            or protocol.get("supcon_geometry", False) or protocol.get("augmentation", "photometric_only") != "photometric_only"
            or set(protocol["artifacts"]) != {"training_eyes.csv", "batch_schedule.csv"}
            or any(sha256_file(out / name) != digest for name, digest in protocol["artifacts"].items())
            or not read_frame(out, "training_eyes.csv").equals(roster)):
        raise ValueError("Invalid or changed locked training protocol")
    schedule = read_frame(out, "batch_schedule.csv")
    verify_schedule(schedule, roster, max(step for _, step in targets), settings["views_per_batch"])
    cache, _ = permitted_cache(settings, cfg, set(roster.image), protocol["cache"])
    return settings, cfg, roster, schedule, cache, targets, sha256_file(path)


def checkpoint_receipt(out, arm, step, cfg, protocol):
    path = checkpoint_directory(out, arm, step)
    header = read_json(path / "checkpoint.json")
    if (header["version"] != 1 or header["arm"] != arm or header["update"] != step
            or header["protocol_sha256"] != protocol or header["source_checkpoint_sha256"] != cfg["checkpoint_sha256"]
            or header["scheduler_last_epoch"] != step or header["views_seen"] != step * 40
            or header["development"] is not None or sha256_file(path / "state.pt") != header["state_sha256"]):
        raise ValueError(f"Unexpected locked checkpoint for {model_key(arm, step)}")
    return header["state_sha256"]


def training_receipts(out, targets, cfg, protocol):
    completed = read_json(out / "training_complete.json")
    checkpoints = {model_key(arm, step): checkpoint_receipt(out, arm, step, cfg, protocol) for arm, step in targets}
    if completed != {"protocol": protocol, "checkpoints": checkpoints}:
        raise ValueError("Training completion differs from the prepared checkpoints")
    return checkpoints


def train(out, *, resume=False, until=None):
    settings, cfg, roster, schedule, cache, targets, protocol = prepared_inputs(out)
    keys = [model_key(*target) for target in targets]
    if until is not None and until not in keys:
        raise ValueError(f"Invalid pause milestone for this prepared run: {until}")
    stop = keys.index(until) + 1 if until is not None else len(targets)
    with FileLock(out / ".training.lock", timeout=0):
        complete = out / "training_complete.json"
        if complete.is_file():
            training_receipts(out, targets, cfg, protocol)
            print(f"Locked training complete in {out}", flush=True)
            return
        if (out / "arms").exists() and not resume:
            raise ValueError("Use --resume with the same locked run name")
        device = setup_long_cuda(cfg)
        receipts = {}
        for arm, step in targets[:stop]:
            _advance(out, arm, step, settings, cfg, roster, None, None, schedule, cache, protocol, device)
            receipts[model_key(arm, step)] = checkpoint_receipt(out, arm, step, cfg, protocol)
        if stop == len(targets):
            commit_receipt(complete, {"protocol": protocol, "checkpoints": receipts})
        else:
            print(f"Paused after {until}. Resume the same run to complete the remaining milestones.", flush=True)


def load_model(out, arm, step, cfg, device, protocol, checkpoints):
    model = _make_model(cfg, ARMS.get(arm, "frozen"), device)
    if arm != "A":
        path = checkpoint_directory(out, arm, step)
        state = read_checkpoint(path, arm, protocol)
        if (state["update"] != step or state["source_checkpoint_sha256"] != cfg["checkpoint_sha256"]
                or read_json(path / "checkpoint.json")["state_sha256"] != checkpoints[model_key(arm, step)]):
            raise ValueError(f"Unexpected lineage for {model_key(arm, step)}")
        model.load_state_dict(state["model"], strict=True)
    model.encoder.freeze(5)
    return model.eval()


def readout_receipt(out, key, checkpoint, protocol, training_sha, cohort_size):
    path = out / "readouts" / key
    receipt = read_json(path / "complete.json")
    if (receipt["state_sha256"] != checkpoint or receipt["protocol"] != protocol or receipt["model"] != key
            or receipt["scope"] != "archived train only" or receipt["training_eyes_sha256"] != training_sha
            or receipt["training_eyes"] != cohort_size or receipt["umap_fit_eyes"] != 3072 or receipt["umap_version"] != UMAP_VERSION
            or receipt["artifacts"] != fitted_artifacts(path)):
        raise ValueError(f"Unexpected training-fitted readout receipt for {key}")
    return sha256_file(path / "complete.json")


def fit_readouts(out):
    _, cfg, roster, _, cache, targets, protocol = prepared_inputs(out)
    with FileLock(out / ".training.lock", timeout=0):
        checkpoints = training_receipts(out, targets, cfg, protocol)
        checkpoints["A"] = cfg["checkpoint_sha256"]
        training_sha = sha256_file(out / "training_eyes.csv")
        complete = out / "fit_complete.json"
        if complete.is_file():
            verify_fitted(out, checkpoints, protocol, training_sha, len(roster))
            print(f"Locked training readouts complete in {out}", flush=True)
            return
        _, _, _, subset, _, _, _, _ = open_study()
        umap_rows = pd.Index(roster.image).get_indexer(subset.image)
        if (umap_rows < 0).any() or not roster.iloc[umap_rows].reset_index(drop=True).equals(subset):
            raise ValueError("UMAP roster must be the fixed inner-training subset of archived train")
        umap_class = setup_umap(out)
        device = setup_long_cuda(cfg)
        base = out / "readouts"
        base.mkdir(exist_ok=True)
        receipts = {}
        for arm, step in (("A", 0), *targets):
            key = model_key(arm, step)
            destination = base / key
            if not destination.exists():
                gc.collect()
                torch.cuda.empty_cache()
                model = load_model(out, arm, step, cfg, device, protocol, checkpoints)
                blocks = collect(model, cache, roster, cfg, device, frozen_reference=arm == "A", extended=False)
                with TemporaryDirectory(prefix=".pending_", dir=base) as temp:
                    staging = Path(temp)
                    for representation in READOUTS:
                        fit_representation(staging, blocks, roster, umap_rows, cfg["seed"], representation,
                                           frozen_reference=arm == "A", umap_class=umap_class)
                    write_json(staging / "complete.json", {"model": key, "state_sha256": checkpoints[key], "protocol": protocol,
                                                           "training_eyes": len(roster), "scope": "archived train only",
                                                           "training_eyes_sha256": training_sha, "umap_fit_eyes": len(subset),
                                                           "umap_fit_roster": roster_digest(subset), "umap_version": UMAP_VERSION,
                                                           "artifacts": fitted_artifacts(staging)})
                    staging.rename(destination)
                print(f"{key}: fitted readouts on {len(roster)} training eyes and UMAP on {len(subset)} training eyes", flush=True)
                del model, blocks
            receipts[key] = readout_receipt(out, key, checkpoints[key], protocol, training_sha, len(roster))
        commit_receipt(complete, {"protocol": protocol, "readouts": receipts})


def verify_fitted(out, checkpoints, protocol, training_sha, cohort_size):
    complete = read_json(out / "fit_complete.json")
    receipts = {key: readout_receipt(out, key, digest, protocol, training_sha, cohort_size)
                for key, digest in checkpoints.items()}
    if complete != {"protocol": protocol, "readouts": receipts}:
        raise ValueError("Fitted readouts differ from their committed training receipt")
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("prepare", "train", "fit"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--include-exploratory-c10000", action="store_true", help="Predeclare an additional C10000 checkpoint")
    parser.add_argument("--resume", action="store_true", help="Resume training from the latest committed step")
    parser.add_argument("--until", choices=[model_key(*target) for target in targets_for(True)], help="Pause after this milestone")
    args = parser.parse_args()
    if args.stage != "train" and (args.resume or args.until):
        parser.error("--resume and --until apply only to training")
    if args.stage != "prepare" and args.include_exploratory_c10000:
        parser.error("Predeclare the exploratory checkpoint during preparation")
    out = run_path(args.run_name)
    if args.stage == "prepare":
        prepare(out, include_exploratory=args.include_exploratory_c10000)
    elif args.stage == "train":
        train(out, resume=args.resume, until=args.until)
    else:
        fit_readouts(out)


if __name__ == "__main__":
    main()
