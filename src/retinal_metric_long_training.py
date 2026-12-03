"""Long V4 training and bounded CUDA checks using the existing raw update path."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize

from scripts.evaluate_retinal_metric import _collect
from scripts.train_retinal_metric import (
    GIB, _batch, _cuda_memory, _make_model, _model_hashes, _optimizer, _update, setup_cuda,
)
from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import GRADES, read_json
from src.retinal_metric_evaluation import (
    attach_quality, classification_tables, collapse_diagnostics, fit_heads, geometry, prediction_frame,
)
from src.retinal_metric_long_data import (
    ARMS, BATCH_VIEWS, inner_partition, nested_schedules, open_prepared, permitted_cache, verify_schedule,
)


def setup_long_cuda(cfg):
    # Keep restart behavior reproducible even when the CUDA process is new.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    return setup_cuda(cfg)


def batch_stream(schedule, cache, cfg, start, stop):
    """Prefetch the locked next update. Prefetch has no random state to resume."""
    eyes = cfg["patients_per_grade"] * 5
    with ThreadPoolExecutor(max_workers=cfg["runtime"]["workers"]) as pool, ThreadPoolExecutor(1) as prefetch:
        def submit(step):
            rows = schedule.iloc[(step - 1) * eyes:step * eyes]
            return prefetch.submit(_batch, cache, rows, "raw", cfg, pool)

        pending = submit(start)
        for step in range(start, stop + 1):
            begins = perf_counter()
            batch = pending.result()
            if step < stop:
                pending = submit(step + 1)
            yield step, batch, begins


def verify_gradient_path(model, stats, *, head_only):
    for index, block in enumerate(model.encoder.blocks):
        should_be_frozen = head_only or index < 2
        if should_be_frozen and any(parameter.grad is not None for parameter in block.parameters()):
            raise RuntimeError(f"Frozen block {index + 1} received a gradient")
    if stats["head_grad_l2"] <= 0 or (not head_only and stats["encoder_grad_l2"] <= 0):
        raise RuntimeError("The objective did not propagate nonzero gradients to the expected trainable path")


def _touch_source(cache, image_ids):
    """Warm the same eligible file-backed crops for every timed candidate."""
    for image in image_ids:
        rgb, _ = cache.read(image)
        rgb.reshape(-1)[::4096].sum()


def _probe_case(out, cfg, cache, schedule, views, warm_views, measured_views, device):
    model = _make_model(cfg, "supcon", device).train()
    before = _model_hashes(model)
    optimizer = _optimizer(model, cfg)
    warm_steps, measured_steps = warm_views // views, measured_views // views
    torch.cuda.reset_peak_memory_stats(device)
    row_history = []
    initial_free = torch.cuda.mem_get_info(device)[0] / GIB
    free_samples = [initial_free]
    stream = batch_stream(schedule, cache, cfg, 1, warm_steps + measured_steps)
    try:
        for step, batch, starts in stream:
            if step == 3:
                model.encoder.freeze(2)
            stats = _update(model, optimizer, batch, "supcon", device, cfg, False)
            verify_gradient_path(model, stats, head_only=step < 3)
            torch.cuda.synchronize(device)
            free = torch.cuda.mem_get_info(device)[0] / GIB
            free_samples.append(free)
            row_history.append({"update": step, "timed": step > warm_steps, "views": views,
                                "seconds": perf_counter() - starts, "driver_free_gib": free,
                                "supcon_loss_minus_uniform_log": stats["loss"] - math.log(views - 1),
                                **stats, **_cuda_memory(device)})
    finally:
        stream.close()
        if row_history:
            pd.DataFrame(row_history).to_csv(out / f"views_{views}_updates.csv", index=False)
    after = _model_hashes(model)
    if (any(before[f"encoder_{index}"] != after[f"encoder_{index}"] for index in (1, 2))
            or any(before[f"encoder_{index}"] == after[f"encoder_{index}"] for index in (3, 4, 5))):
        raise RuntimeError("Probe did not preserve the locked encoder prefix and update its tail")
    timed = pd.DataFrame(row_history).query("timed")
    duration = timed.seconds.sum()
    equal_updates = timed.head(20)
    return {
        "views": views, "status": "measured", "positives_per_anchor": views // 5 - 1,
        "negatives_per_anchor": views - views // 5, "activation_checkpointing": False,
        "warm_views": warm_views, "matched_views": measured_views, "updates_for_matched_views": measured_steps,
        "seconds_for_matched_views": duration, "views_per_second": measured_views / duration,
        "seconds_for_20_updates": equal_updates.seconds.sum(), "views_in_20_updates": 20 * views,
        "median_step_seconds": timed.seconds.median(),
        "median_supcon_loss_minus_uniform_log": timed.supcon_loss_minus_uniform_log.median(),
        "head_gradient_min": timed.head_grad_l2.min(), "encoder_gradient_min": timed.encoder_grad_l2.min(),
        "prefix_equal_tail_updated": True, "driver_free_before_gib": initial_free,
        "minimum_sampled_driver_free_gib": min(free_samples), **_cuda_memory(device),
    }


def run_probe(out, settings, cfg):
    train, _, _ = inner_partition(settings, cfg)
    cache, stamp = permitted_cache(settings, cfg, set(train.image), crosscheck=True)
    warm_views, measured_views = 360, 1200
    schedules = nested_schedules(train, cfg, BATCH_VIEWS, warm_views + measured_views)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "inputs.json", {"scope": "inner optimizer partition", "cache": stamp,
                                    "checkpoint_sha256": cfg["checkpoint_sha256"], "settings": settings})
    device = setup_long_cuda(cfg)
    rows = []
    for views, schedule in schedules.items():
        verify_schedule(schedule, train, (warm_views + measured_views) // views, views)
        path = out / f"views_{views}_schedule.csv"
        schedule.to_csv(path, index=False)
        _touch_source(cache, schedule.image.unique())
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            row = _probe_case(out, {**cfg, "patients_per_grade": views // 10}, cache, schedule,
                              views, warm_views, measured_views, device)
        except torch.cuda.OutOfMemoryError as error:
            row = {"views": views, "status": "cuda_out_of_memory",
                   "error": str(error).splitlines()[0], **_cuda_memory(device)}
        row["schedule_sha256"] = sha256_file(path)
        rows.append(row)
        print(f"{views} views: {row['status']}; {row['peak_reserved_gib']:.2f} GiB peak reserved", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "cuda_probe.csv", index=False)
    measured = [row for row in rows if row["status"] == "measured"]
    safe = [row for row in measured if row["minimum_sampled_driver_free_gib"] >= settings["min_cuda_headroom_gib"]]
    # Prefer the smaller footprint when measured view rates are within 5%.
    fastest = max((row["views_per_second"] for row in safe), default=0)
    selected = min((row["views"] for row in safe if row["views_per_second"] >= .95 * fastest), default=None)
    larger = [row for row in safe if row["views"] > 20]
    larger_top = max((row["views_per_second"] for row in larger), default=0)
    compare = min((row["views"] for row in larger if row["views_per_second"] >= .95 * larger_top), default=None)
    write_json(out / "summary.json", {
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
        "device_memory_gib": torch.cuda.get_device_properties(device).total_memory / GIB,
        "allocator_cap_gib": cfg["runtime"]["cuda_allocator_gib"],
        "minimum_headroom_gib": settings["min_cuda_headroom_gib"],
        "preferred_measured_batch": selected, "larger_safe_batch_for_comparison": compare,
    })


def learning_rate_factor(update, total, schedule):
    """Keep the plateau through decay_start, then reach the floor at the terminal update."""
    start = schedule["decay_start"]
    if schedule["kind"] == "constant" or update <= start:
        return 1.0
    progress = min(1.0, (update - start) / (total - start))
    floor = schedule["floor_ratio"]
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2


def make_scheduler(optimizer, settings):
    def factor(index):
        return learning_rate_factor(index + 1, settings["updates"], settings["schedule"])

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def capture_rng():
    algorithm, integers, position, has_gaussian, gaussian = np.random.get_state()
    return {"python": random.getstate(), "numpy": (algorithm, integers.tolist(), position, has_gaussian, gaussian),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    random.setstate(state["python"])
    algorithm, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def early_stop_update(previous, score, update, min_delta):
    if not math.isfinite(score):
        raise ValueError("The fixed development primary endpoint must be finite")
    if previous["best"] is None or score > previous["best"] + min_delta:
        return {"best": score, "best_update": update, "stale_checks": 0}
    return {**previous, "stale_checks": previous["stale_checks"] + 1}


def matched_early_stop(states, update, policy):
    return (policy["patience"] > 0 and update >= policy["min_update"]
            and all(state["stale_checks"] >= policy["patience"] for state in states))


def patient_coverage(schedule, train, update):
    selected = schedule.loc[schedule["update"].le(update)]
    rows = []
    for level in GRADES:
        group = selected.loc[selected.level.eq(level)]
        available = train.loc[train.level.eq(level), "patient_id"].nunique()
        patients = group.patient_id.value_counts()
        repeat = len(group) - len(patients)
        rows.append({"update": update, "grade": level, "patient_draws": len(group),
                     "unique_patients": len(patients), "eligible_patients": available,
                     "patient_coverage": len(patients) / available, "repeat_draws": repeat,
                     "repeat_fraction": repeat / max(1, len(group)), "max_draws_for_one_patient": int(patients.max())})
    return pd.DataFrame(rows)


def _update_with_embedding_stats(model, optimizer, batch, objective, device, cfg, monitor):
    if not monitor:
        return _update(model, optimizer, batch, objective, device, cfg, False)
    captured = []
    # The existing optimizer update and loss remain the source of truth.
    hook = model.projection.register_forward_hook(lambda _module, _args, output: captured.append(output.detach()))
    try:
        result = _update(model, optimizer, batch, objective, device, cfg, False)
    finally:
        hook.remove()
    vectors = captured[0].float()
    z = normalize(vectors, dim=1, eps=1e-8).cpu().numpy()
    z = z.astype(np.float64)
    centered = z - z.mean(axis=0)
    eigenvalues = np.linalg.eigvalsh((centered @ centered.T) / (len(z) - 1)).clip(min=0)
    variance = eigenvalues.sum()
    probabilities = eigenvalues[eigenvalues > 0] / variance
    label, patient = batch[2].numpy(), batch[3].numpy()
    d0, d1 = label == 0, label == 1
    cross = patient[:, None] != patient
    distances = 1 - (z @ z.T).clip(-1, 1)
    result.update(
        batch_covariance_trace=float(variance),
        batch_effective_rank=float(np.exp(-np.sum(probabilities * np.log(probabilities)))) if variance > 0 else 0.0,
        batch_within_dr0_distance=float(distances[d0[:, None] & d0 & cross].mean()),
        batch_dr0_dr1_distance=float(distances[d0[:, None] & d1 & cross].mean()),
    )
    return result


def _development(out, model, cache, fit, dev, cfg, device, arm):
    """Reuse the fixed training-only fit and natural development metrics from feasibility."""
    model.eval()
    try:
        training_z, _, _ = _collect(model, cache, fit, "raw", cfg, device)
        centroids, probe = fit_heads(training_z, fit, cfg["seed"])
        frame = attach_quality(dev, cfg["quality_manifest"])
        z, raw_norm, logits = _collect(model, cache, frame, "raw", cfg, device)
    finally:
        model.train()
    predictions = prediction_frame(frame, z, centroids, probe, logits)
    metrics, confusion = classification_tables(predictions, arm)
    distances = geometry(z, frame)
    diagnostics = collapse_diagnostics(z, raw_norm)
    predictions.to_csv(out / "development_predictions.csv", index=False)
    metrics.to_csv(out / "development_metrics.csv", index=False)
    confusion.to_csv(out / "development_confusions.csv", index=False)
    distances.to_csv(out / "development_grade_distances.csv", index=False)
    write_json(out / "development_embedding_diagnostics.json", diagnostics)
    np.savez_compressed(out / "training_fitted_readouts.npz", centroids=centroids,
                        probe_coef=probe.coef_, probe_intercept=probe.intercept_, probe_classes=probe.classes_)
    natural = metrics.loc[metrics.cohort.eq("all")]
    full = natural.loc[natural.endpoint.eq("dr0_vs_dr1_to_4")].set_index("head")
    mild = natural.loc[natural.endpoint.eq("dr0_vs_dr1")].set_index("head")
    grade_distance = distances.set_index(["first_grade", "second_grade"])["median"]
    return {
        "probe_macro_f1": float(full.loc["probe", "macro_f1"]),
        "probe_roc_auc": float(full.loc["probe", "roc_auc"]),
        "probe_ap": float(full.loc["probe", "ap"]),
        "probe_qwk": float(full.loc["probe", "qwk"]),
        "centroid_roc_auc": float(full.loc["centroid", "roc_auc"]),
        "centroid_macro_f1": float(full.loc["centroid", "macro_f1"]),
        "dr0_vs_dr1_probe_auc": float(mild.loc["probe", "roc_auc"]),
        "dr0_vs_dr1_probe_ap": float(mild.loc["probe", "ap"]),
        "dr0_vs_dr1_centroid_auc": float(mild.loc["centroid", "roc_auc"]),
        "within_dr0_median": float(grade_distance.loc[(0, 0)]),
        "dr0_dr1_median": float(grade_distance.loc[(0, 1)]),
        "within_vs_dr0_dr1_median_gap": float(grade_distance.loc[(0, 1)] - grade_distance.loc[(0, 0)]),
        "development_effective_rank": float(diagnostics["effective_rank"]),
        "development_covariance_trace": float(diagnostics["covariance_trace"]),
    }


def checkpoint_directory(root, arm, update):
    return root / "arms" / arm / "checkpoints" / f"update_{update:06d}"


def latest_checkpoint(root, arm):
    folder = root / "arms" / arm / "checkpoints"
    if not folder.is_dir():
        return None
    candidates = sorted(path for path in folder.glob("update_*") if path.is_dir() and (path / "state.pt").is_file())
    return candidates[-1] if candidates else None


def _snapshot(root, arm, protocol, model, optimizer, scheduler, history, early, initial_hashes,
              train, schedule, fit, dev, cache, cfg, settings, device):
    update = history[-1]["update"]
    checkpoint_dir = checkpoint_directory(root, arm, update)
    checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir.exists():
        raise FileExistsError(checkpoint_dir)
    hashes = _model_hashes(model)
    frozen = 5 if update <= settings["head_only_updates"] else 2
    if any(hashes[f"encoder_{i}"] != initial_hashes[f"encoder_{i}"] for i in range(1, frozen + 1)):
        raise RuntimeError("Checkpoint changed a frozen V3 encoder block")
    with TemporaryDirectory(prefix=".pending_", dir=checkpoint_dir.parent) as temp:
        staging = Path(temp)
        evaluation = None
        if update in settings["evaluate_at"]:
            evaluation = _development(staging, model, cache, fit, dev, cfg, device, arm)
            early = early_stop_update(early, evaluation["probe_macro_f1"], update,
                                      settings["early_stopping"]["min_delta"])
        pd.DataFrame(history).to_csv(staging / "training_history.csv", index=False)
        patient_coverage(schedule, train, update).to_csv(staging / "patient_coverage.csv", index=False)
        header = {"version": 1, "arm": arm, "protocol_sha256": protocol, "update": update,
                  "views_seen": update * settings["views_per_batch"], "development": evaluation,
                  "early_stopping": early, "scheduler_last_epoch": scheduler.last_epoch,
                  "torch": str(torch.__version__), "device": torch.cuda.get_device_name(device),
                  "source_checkpoint_sha256": cfg["checkpoint_sha256"], "parameter_hashes": hashes}
        state = {**header, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "rng": capture_rng(), "history": history,
                 "initial_parameter_hashes": initial_hashes}
        with (staging / "state.pt").open("xb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        write_json(staging / "checkpoint.json", {**header, "state_sha256": sha256_file(staging / "state.pt")})
        staging.rename(checkpoint_dir)
    if evaluation is not None:
        print(f"{arm} development at {update}: macro F1 {evaluation['probe_macro_f1']:.4f}, "
              f"DR0/DR1 AUC {evaluation['dr0_vs_dr1_probe_auc']:.4f}, "
              f"effective rank {evaluation['development_effective_rank']:.2f}", flush=True)
    return early


def read_checkpoint(path, arm, protocol):
    header = read_json(path / "checkpoint.json")
    if (header["version"] != 1 or header["arm"] != arm or header["protocol_sha256"] != protocol
            or sha256_file(path / "state.pt") != header["state_sha256"]):
        raise ValueError(f"Checkpoint integrity or experiment identity failed: {path}")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
    if (state["update"] != header["update"] or state["protocol_sha256"] != protocol
            or len(state["history"]) != state["update"] or state["scheduler"]["last_epoch"] != state["update"]):
        raise ValueError("Checkpoint model, training history, and scheduler disagree")
    return state


def _advance(root, arm, target, settings, cfg, train, fit, dev, schedule, cache, protocol, device, *, stream=batch_stream):
    latest = latest_checkpoint(root, arm)
    if latest is not None and read_json(latest / "checkpoint.json")["update"] >= target:
        return
    gc.collect()
    torch.cuda.empty_cache()
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    objective = ARMS[arm]
    model = _make_model(cfg, objective, device).train()
    optimizer = _optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, settings)
    initial_hashes = _model_hashes(model)
    history = []
    early = {"best": None, "best_update": None, "stale_checks": 0}
    if latest is not None:
        state = read_checkpoint(latest, arm, protocol)
        if state["initial_parameter_hashes"] != initial_hashes or state["source_checkpoint_sha256"] != cfg["checkpoint_sha256"]:
            raise ValueError("Resume requires the same V3 initialization and projection seed")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if [group["lr"] for group in optimizer.param_groups] != scheduler.get_last_lr():
            raise ValueError("Resume would change the next learning rate")
        restore_rng(state["rng"])
        history, early = state["history"], state["early_stopping"]
        del state
    checkpoint_every, warm = settings["checkpoint_every"], settings["head_only_updates"]
    decay = settings["loss_ema_decay"]
    ema = history[-1]["loss_ema"] if history else None
    torch.cuda.reset_peak_memory_stats(device)
    for step, batch, begins in stream(schedule, cache, cfg, len(history) + 1, target):
        head_only = step <= warm
        frozen = 5 if head_only else 2
        if model.encoder.frozen_blocks != frozen:
            model.encoder.freeze(frozen)
        rates = scheduler.get_last_lr()
        monitor = (step in (1, warm + 1, settings["updates"]) or step % settings["monitor_every"] == 0
                   or step in settings["evaluate_at"])
        stats = _update_with_embedding_stats(model, optimizer, batch, objective, device, cfg, monitor)
        verify_gradient_path(model, stats, head_only=head_only)
        scheduler.step()
        ema = stats["loss"] if ema is None else decay * ema + (1 - decay) * stats["loss"]
        if objective == "supcon":
            stats["supcon_loss_minus_uniform_log"] = stats["loss"] - math.log(len(batch[0]) - 1)
        history.append({"update": step, "views_seen": step * len(batch[0]), "head_lr": rates[0],
                        "encoder_lr": 0.0 if head_only else rates[1],
                        "loss_ema": ema, "frozen_encoder_blocks": frozen, "seconds": perf_counter() - begins,
                        **stats, **_cuda_memory(device)})
        if step % checkpoint_every == 0 or step == target:
            early = _snapshot(root, arm, protocol, model, optimizer, scheduler, history, early, initial_hashes,
                              train, schedule, fit, dev, cache, cfg, settings, device)
            print(f"{arm} committed update {step} of {settings['updates']}", flush=True)


def run_training(root, arms, *, until=None, resume=False):
    settings, cfg, train, fit, dev, schedule, cache, protocol = open_prepared(root)
    limit = settings["updates"] if until is None else until
    if not 1 <= limit <= settings["updates"]:
        raise ValueError("Pause must be within the prepared update budget")
    with FileLock(root / ".training.lock", timeout=0):
        ledger = root / "training_arms.json"
        if ledger.exists():
            if not resume or read_json(ledger) != {"arms": list(arms), "protocol_sha256": protocol}:
                raise ValueError("Resume the same run with the original ordered arm list")
        else:
            if resume:
                raise ValueError("No previous training invocation for this prepared run")
            write_json(ledger, {"arms": list(arms), "protocol_sha256": protocol})
        stop_file = root / "early_stop.json"
        if stop_file.exists():
            print(f"Matched early stop recorded at update {read_json(stop_file)['update']}", flush=True)
            return
        device = setup_long_cuda(cfg)
        targets = sorted({limit, *(step for step in settings["evaluate_at"] if step <= limit)})
        for target in targets:
            for arm in arms:
                _advance(root, arm, target, settings, cfg, train, fit, dev, schedule, cache, protocol, device)
            if target in settings["evaluate_at"]:
                states = [read_json(checkpoint_directory(root, arm, target) / "checkpoint.json")["early_stopping"]
                          for arm in arms]
                if matched_early_stop(states, target, settings["early_stopping"]):
                    write_json(stop_file, {"update": target, "arms": arms, "states": states,
                                           "endpoint": "development common linear-probe macro F1"})
                    print(f"Matched early stop at update {target}", flush=True)
                    return
