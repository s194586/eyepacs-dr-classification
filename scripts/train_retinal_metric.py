"""Prepare, verify, and train the separate supervised V4 EyePACS experiment."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inpainting_experiment import sha256_file, write_json
from src.retinal_metric_data import (
    ARMS, CONFIG, TUNE_ENCODER, EyeCache, make_inputs, open_run, prepare_run, read_frame, read_json,
)
from src.retinal_metric_losses import semi_hard_triplet, supervised_contrastive
from src.retinal_metric_model import (
    ENCODER_PARAMETERS, HEAD_PARAMETERS, WIDTHS, RetinalMetricModel, load_v3_encoder,
)
from src.retinal_restoration_data import compute_device


TRAINED_ARMS = tuple(arm for arm in ARMS if arm != "A")
GIB = 2**30


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "probe", "train"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--scope", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--arms", choices=TRAINED_ARMS, nargs="+")
    args = parser.parse_args()
    if args.stage != "prepare" and (args.updates is not None or args.scope != "pilot"):
        parser.error("Choose scope and updates during preparation")
    if args.arms and args.stage != "train":
        parser.error("--arms selects training arms")
    return args


def setup_cuda(cfg):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = compute_device("cuda:0", True)
    torch.backends.cudnn.benchmark = False
    cap = min(1.0, cfg["runtime"]["cuda_allocator_gib"] * GIB / torch.cuda.get_device_properties(device).total_memory)
    torch.cuda.set_per_process_memory_fraction(cap, device)
    return device


def _make_model(cfg, objective, device):
    torch.manual_seed(cfg["seed"])
    encoder = load_v3_encoder(cfg["checkpoint"], cfg["checkpoint_sha256"])
    model = RetinalMetricModel(encoder, cfg, classifier=objective == "cross_entropy")
    return model.to(device=device, memory_format=torch.channels_last)


def _optimizer(model, cfg):
    head = list(model.projection.parameters())
    if model.classifier is not None:
        head.extend(model.classifier.parameters())
    return torch.optim.AdamW(
        [{"params": head, "lr": cfg["head_lr"]},
         {"params": model.encoder.parameters(), "lr": cfg["encoder_lr"]}],
        weight_decay=cfg["weight_decay"],
    )


def _hash_module(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _model_hashes(model):
    result = {f"encoder_{i}": _hash_module(block) for i, block in enumerate(model.encoder.blocks, 1)}
    result["projection"] = _hash_module(model.projection)
    if model.classifier is not None:
        result["classifier"] = _hash_module(model.classifier)
    return result


def _batch(cache, frame, mode, cfg, pool):
    gains = frame[["value_0", "value_1", "value_2"]].to_numpy()
    rgb, field = make_inputs(cache, frame.image.tolist(), mode, cfg, pool,
                             list(zip(frame.augmentation, gains, strict=True)))
    labels = np.repeat(frame.level.to_numpy(dtype=np.int64), 2)
    patient, _ = pd.factorize(frame.patient_id, sort=True)
    return rgb, field, torch.from_numpy(labels), torch.from_numpy(np.repeat(patient, 2))


def _grad_norm(module, device):
    norms = [parameter.grad.detach().norm() for parameter in module.parameters() if parameter.grad is not None]
    return torch.stack(norms).norm() if norms else torch.zeros((), device=device)


def _update(model, optimizer, batch, objective, device, cfg, checkpoint_blocks):
    rgb, field, labels, patients = (value.to(device, non_blocking=True) for value in batch)
    rgb = rgb.float().div_(255)
    optimizer.zero_grad(set_to_none=True)
    if model.encoder.frozen_blocks == 5:
        chunk = cfg["runtime"]["encoder_chunk"]
        descriptor = torch.cat([model.descriptor(first, second)
                                for first, second in zip(rgb.split(chunk), field.split(chunk), strict=True)])
    else:
        descriptor = model.descriptor(rgb, field, checkpoint_blocks=checkpoint_blocks)
    embedding, pre_normalized = model.embed(descriptor)
    active = None
    if objective == "supcon":
        loss = supervised_contrastive(embedding, labels, cfg["temperature"])
    elif objective == "triplet":
        loss, active = semi_hard_triplet(embedding, labels, patients, cfg["triplet_margin"])
    else:
        loss = F.cross_entropy(model.classifier(embedding), labels)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite {objective} loss")
    loss.backward()
    with torch.no_grad():
        same = labels[:, None].eq(labels[None, :])
        cross = patients[:, None].ne(patients[None, :])
        distance = 1 - (embedding @ embedding.T).clamp(-1, 1)
        values = {
            "loss": loss,
            "head_grad_l2": _grad_norm(model.projection, device),
            "encoder_grad_l2": _grad_norm(model.encoder, device),
            "same_grade_cross_patient_distance": distance[same & cross].mean(),
            "different_grade_distance": distance[~same & cross].mean(),
            "mean_embedding_direction_norm": embedding.mean(dim=0).norm(),
            "mean_pre_normalization_norm": pre_normalized.norm(dim=1).mean(),
        }
        if active is not None:
            values["active_triplet_fraction"] = active
        measured = torch.stack(tuple(values.values())).cpu().numpy()
        if not np.isfinite(measured).all():
            raise FloatingPointError(f"Nonfinite {objective} diagnostics")
    optimizer.step()
    return dict(zip(values, measured.tolist(), strict=True))


def _cuda_memory(device):
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB}


@torch.no_grad()
def _verify_shapes(model, batch, cfg, device):
    rgb = batch[0][:1].to(device).float().div_(255)
    field = batch[1][:1].to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        maps = model.encoder(rgb, capture_all=True)
    feature_shapes = [list(value.shape) for value in maps]
    expected = [[1, width, 512 // (2**index), 512 // (2**index)] for index, width in enumerate(WIDTHS)]
    blocks = [sum(value.numel() for value in block.parameters()) for block in model.encoder.blocks]
    descriptor = model.descriptor(rgb, field)
    vectors, _ = model.embed(descriptor)
    head = sum(value.numel() for value in model.projection.parameters())
    if (feature_shapes != expected or tuple(blocks) != ENCODER_PARAMETERS or head != HEAD_PARAMETERS
            or tuple(descriptor.shape) != (1, 768) or tuple(vectors.shape) != (1, 256)
            or not torch.allclose(vectors.norm(dim=1), torch.ones(1, device=device), atol=1e-6)):
        raise ValueError("Encoder, descriptor, or projection differs from the approved design")
    return {
        "checkpoint_sha256": cfg["checkpoint_sha256"], "strict_load_and_equal_weights": True,
        "decoder_parameters": 0, "input_shape": list(rgb.shape), "feature_shapes": feature_shapes,
        "encoder_block_parameters": blocks, "encoder_parameters": sum(blocks),
        "descriptor_shape": list(descriptor.shape), "embedding_shape": list(vectors.shape),
        "projection_parameters": head, "metric_model_parameters": sum(blocks) + head,
        "cross_entropy_linear_parameters": 256 * 5 + 5,
    }


def _probe_case(cfg, device, batch, checkpoint_blocks):
    model = _make_model(cfg, "supcon", device).train()
    model.encoder.freeze(2)
    optimizer = _optimizer(model, cfg)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    diagnostics = [_update(model, optimizer, batch, "supcon", device, cfg, checkpoint_blocks) for _ in range(3)]
    torch.cuda.synchronize(device)
    return {"views": len(batch[0]), "activation_checkpointing": checkpoint_blocks, "status": "measured",
            "seconds_for_three_updates": perf_counter() - started,
            "head_grad_l2": diagnostics[0]["head_grad_l2"], "encoder_grad_l2": diagnostics[0]["encoder_grad_l2"],
            **_cuda_memory(device)}


def _probe(root, cfg, device):
    out = root / "probe"
    out.mkdir(exist_ok=False)
    cache = EyeCache(root)
    first = read_frame(root, "batch_schedule.csv").query("update == 1")
    with ThreadPoolExecutor(max_workers=cfg["runtime"]["workers"]) as pool:
        smaller = _batch(cache, first.loc[first.level.isin((0, 2, 4))], "raw", cfg, pool)
        target = _batch(cache, first, "raw", cfg, pool)
    reference = _make_model(cfg, "supcon", device)
    write_json(out / "architecture.json", _verify_shapes(reference, target, cfg, device))
    del reference
    candidates = []
    for batch, checkpoint_blocks in ((smaller, False), (target, False), (target, True)):
        if checkpoint_blocks and candidates[-1]["status"] == "measured":
            break
        gc.collect()
        torch.cuda.empty_cache()
        try:
            row = _probe_case(cfg, device, batch, checkpoint_blocks)
        except torch.cuda.OutOfMemoryError:
            row = {"views": len(batch[0]), "activation_checkpointing": checkpoint_blocks, "status": "allocator_limit",
                   **_cuda_memory(device)}
        candidates.append(row)
        print(f"CUDA probe {row['views']} views: {row['status']}; {row['peak_reserved_gib']:.2f} GiB reserved",
              flush=True)
    pd.DataFrame(candidates).to_csv(out / "cuda_probe.csv", index=False)
    selected = candidates[-1]
    if selected["views"] != len(target[0]) or selected["status"] != "measured":
        raise RuntimeError("The matched logical batch did not fit the tested CUDA strategies")
    if selected["head_grad_l2"] <= 0 or selected["encoder_grad_l2"] <= 0:
        raise RuntimeError("The SupCon CUDA probe did not propagate gradients")
    write_json(out / "complete.json", {
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda,
        "device_memory_gib": torch.cuda.get_device_properties(device).total_memory / GIB,
        "configured_allocator_gib": cfg["runtime"]["cuda_allocator_gib"],
        "selected_views": selected["views"], "activation_checkpointing": selected["activation_checkpointing"],
    })


def _arm(root, name, cfg, prepared, device, probe):
    out = root / "arms" / name
    out.mkdir(parents=True, exist_ok=False)
    mode, objective = ARMS[name]
    cache = EyeCache(root)
    schedule = read_frame(root, "batch_schedule.csv")
    if sha256_file(root / "batch_schedule.csv") != prepared["artifacts"]["batch_schedule.csv"]:
        raise ValueError("Batch and augmentation schedule changed")
    batches = list(schedule.groupby("update", sort=True))
    if len(batches) != prepared["updates"] or any(2 * len(frame) != probe["selected_views"] for _, frame in batches):
        raise ValueError("The matched schedule disagrees with the verified training budget")
    gc.collect()
    torch.cuda.empty_cache()
    model = _make_model(cfg, objective, device).train()
    before = _model_hashes(model)
    optimizer = _optimizer(model, cfg)
    train_tail = name in TUNE_ENCODER
    started = perf_counter()
    log = []
    torch.cuda.reset_peak_memory_stats(device)
    with ThreadPoolExecutor(max_workers=cfg["runtime"]["workers"]) as pool, ThreadPoolExecutor(1) as prefetch:
        pending = prefetch.submit(_batch, cache, batches[0][1], mode, cfg, pool)
        for index, (step, frame) in enumerate(batches):
            step_start = perf_counter()
            batch = pending.result()
            if index + 1 < len(batches):
                pending = prefetch.submit(_batch, cache, batches[index + 1][1], mode, cfg, pool)
            if train_tail and step == cfg["warmup_updates"] + 1:
                model.encoder.freeze(2)
            stats = _update(model, optimizer, batch, objective, device, cfg, probe["activation_checkpointing"])
            if (not train_tail or step <= cfg["warmup_updates"]) and stats["encoder_grad_l2"] != 0:
                raise RuntimeError("A frozen encoder received a gradient")
            log.append({"update": int(step), "views": len(batch[0]), "frozen_encoder_blocks": model.encoder.frozen_blocks,
                        **stats, **_cuda_memory(device), "seconds": perf_counter() - step_start})
            if step in (1, cfg["warmup_updates"]) or step % 50 == 0 or step == len(batches):
                print(f"{name} {step}/{len(batches)} updates, loss {stats['loss']:.5f}, "
                      f"{log[-1]['peak_reserved_gib']:.2f} GiB reserved", flush=True)
    after = _model_hashes(model)
    changes = {key: before[key] != after[key] for key in before}
    expect_changed = {"projection"} | ({"encoder_3", "encoder_4", "encoder_5"} if train_tail else set())
    if objective == "cross_entropy":
        expect_changed.add("classifier")
    if {key for key, changed in changes.items() if changed} != expect_changed:
        raise RuntimeError(f"Unexpected parameter changes in {name}: {changes}")
    if train_tail and not any(row["encoder_grad_l2"] > 0 for row in log[cfg["warmup_updates"]:]):
        raise RuntimeError("Fine-tuned encoder tail received no nonzero gradients")
    pd.DataFrame(log).to_csv(out / "training_curves.csv", index=False)
    state_path = out / "metric_model.pt"
    torch.save({"arm": name, "source_checkpoint_sha256": cfg["checkpoint_sha256"], "updates": len(log),
                "model_state": model.state_dict()}, state_path)
    write_json(out / "complete.json", {
        "arm": name, "preprocessing": mode, "objective": objective, "scope": prepared["scope"],
        "updates": len(log), "views": int(schedule.shape[0] * 2), "warmup_updates": cfg["warmup_updates"],
        "trainable_encoder_blocks": [3, 4, 5] if train_tail else [],
        "batch_schedule_sha256": prepared["artifacts"]["batch_schedule.csv"],
        "weights_sha256": sha256_file(state_path), "before_hashes": before, "after_hashes": after,
        "parameter_changes": changes, **_cuda_memory(device), "seconds": perf_counter() - started,
    })


def main():
    args = _arguments()
    if args.stage == "prepare":
        prepare_run(args.config, args.run_name, scope=args.scope, updates=args.updates)
        return
    root, prepared, cfg = open_run(args.run_name)
    device = setup_cuda(cfg)
    if args.stage == "probe":
        _probe(root, cfg, device)
        return
    probe = read_json(root / "probe" / "complete.json")
    if prepared["scope"] == "final" and not args.arms:
        raise ValueError("Select the final arms explicitly")
    for name in dict.fromkeys(args.arms or TRAINED_ARMS):
        _arm(root, name, cfg, prepared, device, probe)


if __name__ == "__main__":
    main()
