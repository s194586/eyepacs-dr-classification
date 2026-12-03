"""Probe and run the resumable raw V4 study on the existing inner development split."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import read_frame, read_json
from src.retinal_metric_evaluation import paired_comparisons
from src.retinal_metric_long_data import (
    ARMS, BATCH_VIEWS, CONFIG, inner_partition, nested_schedules, new_path, permitted_cache, prepare, settings_and_config,
)
from src.retinal_metric_long_training import checkpoint_directory, latest_checkpoint, run_probe, run_training


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("probe", "compare", "prepare", "train", "summarize"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--views", type=int, choices=BATCH_VIEWS, help="Override the prepared logical batch size")
    parser.add_argument("--arms", choices=tuple(ARMS), nargs="+", help="Training arms, default C and D")
    parser.add_argument("--until", type=int, help="Commit a checkpoint and pause at this optimizer update")
    parser.add_argument("--resume", action="store_true", help="Resume from the newest committed checkpoint")
    args = parser.parse_args()
    if args.stage != "train" and (args.arms or args.until is not None or args.resume):
        parser.error("--arms, --until and --resume are training options")
    if args.views is not None and args.stage not in ("prepare", "compare"):
        parser.error("--views applies to preparation and short batch comparisons")
    return args


def _prepare(root, settings, cfg):
    train, fit, dev = inner_partition(settings, cfg)
    _, stamp = permitted_cache(settings, cfg, set(train.image) | set(dev.image), crosscheck=True)
    prepare(root, settings, cfg, train, fit, dev, stamp)
    print(f"Prepared {settings['updates']} updates on the original inner split in {root}", flush=True)


def _compare(root, settings, cfg, larger):
    if larger not in (40, 60):
        raise ValueError("Compare 20 views with a measured larger batch size")
    train, fit, dev = inner_partition(settings, cfg)
    _, stamp = permitted_cache(settings, cfg, set(train.image) | set(dev.image), crosscheck=True)
    view_budget, warm_views = 2400, 240
    schedules = nested_schedules(train, cfg, (20, larger), view_budget)
    root.mkdir(parents=True, exist_ok=False)
    equal_updates = view_budget // larger
    for views, schedule in schedules.items():
        total, warm = view_budget // views, warm_views // views
        fixed = {**settings, "views_per_batch": views, "updates": total, "head_only_updates": warm,
                 "evaluate_at": sorted({equal_updates, total}), "monitor_every": 10,
                 "schedule": {"kind": "constant", "decay_start": 0, "floor_ratio": 1.0},
                 "early_stopping": {**settings["early_stopping"], "patience": 0}}
        data_cfg = {**cfg, "patients_per_grade": views // 10, "warmup_updates": warm}
        case = root / f"views_{views}"
        prepare(case, fixed, data_cfg, train, fit, dev, stamp, schedule)
        run_training(case, ("C",))
    rows = []
    for comparison, steps in (
        ("matched_updates", {20: equal_updates, larger: equal_updates}),
        ("matched_views", {20: view_budget // 20, larger: equal_updates}),
    ):
        for views, step in steps.items():
            path = checkpoint_directory(root / f"views_{views}", "C", step)
            saved = read_json(path / "checkpoint.json")
            history = pd.read_csv(path / "training_history.csv")
            rows.append({"comparison": comparison, "views_per_batch": views, "updates": step,
                         "total_views": saved["views_seen"], "training_step_seconds": history.seconds.sum(),
                         "peak_reserved_gib": history.peak_reserved_gib.max(),
                         **saved["development"]})
    pd.DataFrame(rows).to_csv(root / "matched_budgets.csv", index=False)
    write_json(root / "complete.json", {"scope": "bounded development implementation check",
                                        "head_only_views": warm_views, "matched_views": view_budget,
                                        "arms": ["C"], "equal_updates": equal_updates,
                                        "batch_schedules": {str(views): sha256_file(
                                            root / f"views_{views}" / "batch_schedule.csv") for views in schedules}})


def _summarize(root):
    arms = read_json(root / "training_arms.json")["arms"]
    paths = {arm: latest_checkpoint(root, arm) for arm in arms}
    if any(path is None for path in paths.values()):
        raise ValueError("Every requested arm needs a committed checkpoint")
    latest = {arm: read_json(path / "checkpoint.json") for arm, path in paths.items()}
    snapshot = "_".join(f"{arm}{info['update']:06d}" for arm, info in latest.items())
    out = root / "summaries" / snapshot
    if (out / "complete.json").is_file():
        print(f"Summary already available in {out}", flush=True)
        return
    rows, coverage = [], []
    for arm, path in paths.items():
        for checkpoint_path in sorted(path.parent.glob("update_*")):
            row = read_json(checkpoint_path / "checkpoint.json")
            if row["update"] > latest[arm]["update"]:
                continue
            coverage.append(pd.read_csv(checkpoint_path / "patient_coverage.csv").assign(arm=arm))
            if row["development"] is not None:
                rows.append({"arm": arm, "update": row["update"], "views_seen": row["views_seen"], **row["development"]})
    milestones = pd.DataFrame(rows)
    if len(arms) > 1 and not milestones.empty:
        milestones["matched_across_arms"] = milestones["update"].map(milestones.groupby("update").arm.nunique()).eq(len(arms))
    paired = []
    if set(arms) == {"C", "D"} and not milestones.empty:
        cfg = read_json(root / "config.json")
        for update in milestones.loc[milestones.matched_across_arms, "update"].unique():
            cases = {arm: checkpoint_directory(root, arm, int(update)) for arm in arms}
            frames = {arm: read_frame(case, "development_predictions.csv") for arm, case in cases.items()}
            metrics = pd.concat([pd.read_csv(case / "development_metrics.csv") for case in cases.values()])
            paired.append(paired_comparisons(frames, metrics, [("D", "C")],
                                             cfg["runtime"]["bootstrap_draws"], cfg["seed"]).assign(update=int(update)))
    out.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".pending_", dir=out.parent) as temp:
        staging = Path(temp)
        milestones.to_csv(staging / "development_milestones.csv", index=False)
        pd.concat([pd.read_csv(path / "training_history.csv").assign(arm=arm) for arm, path in paths.items()]).to_csv(
            staging / "training_history.csv", index=False)
        pd.concat(coverage, ignore_index=True).to_csv(staging / "patient_coverage.csv", index=False)
        if paired:
            pd.concat(paired, ignore_index=True).to_csv(staging / "paired_development.csv", index=False)
        stop_path = root / "early_stop.json"
        stop = read_json(stop_path) if stop_path.exists() else None
        if stop is not None and stop["update"] > min(row["update"] for row in latest.values()):
            stop = None
        write_json(staging / "complete.json", {"latest_updates": {arm: row["update"] for arm, row in latest.items()},
                                               "early_stop": stop})
        staging.rename(out)
    print(f"Development summaries in {out}", flush=True)


def main():
    args = _arguments()
    root = new_path(args.run_name)
    if args.stage == "train":
        run_training(root, tuple(dict.fromkeys(args.arms or ARMS)), until=args.until, resume=args.resume)
    elif args.stage == "summarize":
        _summarize(root)
    else:
        settings, cfg = settings_and_config(args.config)
        if args.stage == "probe":
            run_probe(root, settings, cfg)
        elif args.stage == "compare":
            _compare(root, settings, cfg, args.views or settings["views_per_batch"])
        else:
            if args.views is not None:
                settings["views_per_batch"] = args.views
                cfg["patients_per_grade"] = args.views // 10
            _prepare(root, settings, cfg)


if __name__ == "__main__":
    main()
