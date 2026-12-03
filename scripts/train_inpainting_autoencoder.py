"""Train the focused V2 baseline on healthy training patients; never open test images."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.autoencoder_checkpoint import (
    atomic_torch_save, build_training_checkpoint, load_training_checkpoint,
    restore_training_checkpoint, validate_experiment_config,
)
from src.inpainting_autoencoder_model import InpaintingAutoencoder
from src.inpainting_anomaly import inpainting_loss, region_l1
from src.inpainting_experiment import (
    ARCHITECTURE, evaluate_loader, experiment_frames, load_splits, make_loader,
    new_output, project_path, sha256_file, split_digest, summarize_scores, v2_output, write_json,
)


DEFAULTS = {
    "labels_csv": "data/eyepacs_raw/trainLabels.csv",
    "images_dir": "data/eyepacs_raw/train", "image_size": 512,
    "base_channels": 32, "patch_size": 32, "mask_fraction": .25,
    "mask_threshold": .02, "visible_weight": 0.0,
    "batch_size": 4, "learning_rate": 1e-4, "weight_decay": 1e-4,
    "patience": 8, "seed": 42, "num_workers": 2, "device": "auto", "amp": True,
    "eval_every": 5, "eval_patterns": 4, "pattern_batch_size": 2,
    "score_patch_size": 32, "top_k": 5,
    "max_train_samples": 0, "max_healthy_val_samples": 0,
    "max_validation_samples": 128,
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Own last_checkpoint.pt; saved settings are restored")
    parser.add_argument("--epochs", type=int, default=30, help="Total epochs including completed epochs")
    parser.add_argument("--smoke-test", action="store_true", help="One epoch, 4 train/4 healthy val/8 diagnostic samples")
    for name, default in DEFAULTS.items():
        kwargs = {"default": None, "type": type(default)}
        if isinstance(default, bool):
            kwargs = {"default": None, "action": argparse.BooleanOptionalAction}
        if name == "image_size":
            kwargs["choices"] = (256,512)
        if name == "patch_size":
            kwargs["choices"] = (16,32)
        if name == "device":
            kwargs["choices"] = ("auto","cuda","cpu")
        parser.add_argument("--"+name.replace("_","-"), **kwargs)
    return parser.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cv2.setNumThreads(1)


def resolve_config(args, checkpoint=None):
    config = dict(DEFAULTS)
    if checkpoint:
        if checkpoint["experiment_config"].get("architecture") != ARCHITECTURE:
            raise ValueError("Expected a V2 inpainting checkpoint")
        config.update(checkpoint["experiment_config"])
    config.update({k:getattr(args,k) for k in DEFAULTS if getattr(args,k) is not None})
    if args.smoke_test:
        if checkpoint:
            raise ValueError("Resume the saved smoke configuration without --smoke-test")
        args.epochs = 1
        for key, cap in (("max_train_samples",4),("max_healthy_val_samples",4),("max_validation_samples",8)):
            config[key] = min(config[key] or cap,cap)
    if config["device"] == "auto":
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    for key in ("labels_csv","images_dir"):
        config[key] = str(project_path(config[key]))
    config["architecture"] = ARCHITECTURE
    config["labels_sha256"] = sha256_file(config["labels_csv"])
    for key in ("base_channels","batch_size","patience","eval_every","eval_patterns",
                "pattern_batch_size","score_patch_size","top_k"):
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if args.epochs <= 0 or config["num_workers"] < 0 or config["seed"] < 0:
        raise ValueError("Invalid epoch count, worker count or seed")
    if config["image_size"] not in (256,512) or config["patch_size"] not in (16,32):
        raise ValueError("Unsupported image/patch size")
    if not 0 < config["mask_fraction"] < 1 or not 0 <= config["visible_weight"] <= .1:
        raise ValueError("Use mask_fraction in (0,1) and visible_weight in [0,0.1]")
    if not 0 <= config["mask_threshold"] <= 1:
        raise ValueError("mask_threshold must lie in [0,1]")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid learning rate/weight decay")
    if any(config[k] < 0 for k in ("max_train_samples","max_healthy_val_samples","max_validation_samples")):
        raise ValueError("Subset limits must be nonnegative; zero means all")
    if config["eval_patterns"] % 4:
        raise ValueError("eval_patterns must be a multiple of four for full coverage")
    if config["image_size"] % config["score_patch_size"]:
        raise ValueError("score_patch_size must divide image_size")
    return config


def healthy_epoch(model, loader, device, *, optimizer=None, scaler=None,
                  use_amp=True, visible_weight=0):
    training = optimizer is not None
    model.train(training)
    total, objective, count, coverage_total = 0., 0., 0, 0.
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in loader:
            if training and ((batch["level"] != 0).any() or any(s != "train" for s in batch["split"])):
                raise ValueError("Only healthy training images may update gradients")
            if not training and ((batch["level"] != 0).any() or any(s != "val" for s in batch["split"])):
                raise ValueError("Checkpoint selection requires healthy validation")
            target, inputs = batch["image"].to(device), batch["input"].to(device)
            hidden, valid = batch["hidden_mask"].to(device), batch["valid_mask"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
                prediction = model(inputs)
                loss = inpainting_loss(prediction,target,hidden,valid,visible_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite inpainting loss")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n = len(target)
            total += float(region_l1(prediction.detach(),target,hidden).sum())
            objective += float(loss.detach())*n
            coverage_total += float((hidden.flatten(1).sum(1)/valid.flatten(1).sum(1)).sum())
            count += n
    return {"masked_l1":total/count,"objective":objective/count,"hidden_fraction":coverage_total/count}


def main(argv=None):
    args = parse_args(argv)
    checkpoint = load_training_checkpoint(project_path(args.resume)) if args.resume else None
    config = resolve_config(args,checkpoint)
    set_seed(config["seed"])
    labels = load_splits(config)
    config["split_sha256"] = split_digest(labels)
    train_frame, healthy_frame, diagnostic_frame = experiment_frames(labels, config)
    if checkpoint:
        validate_experiment_config(checkpoint["experiment_config"],config)
        resume_path = project_path(args.resume)
        run_dir = v2_output(resume_path.parent)
        if resume_path.name != "last_checkpoint.pt" or str(run_dir) != checkpoint.get("run_dir"):
            raise ValueError("Resume requires the original run's last_checkpoint.pt")
        if args.output_dir and project_path(args.output_dir) != run_dir:
            raise ValueError("Resume writes to the original run directory")
        stored = pd.read_csv(run_dir/"split_manifest.csv")
        if split_digest(stored) != config["split_sha256"]:
            raise ValueError("Stored split manifest differs from checkpoint")
        for name,frame in (("train_used",train_frame),("healthy_val_used",healthy_frame),("diagnostic_val_used",diagnostic_frame)):
            if pd.read_csv(run_dir/f"{name}.csv").image.tolist() != frame.image.tolist():
                raise ValueError(f"Resume subset differs: {name}")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        run_dir = new_output(args.output_dir or Path("results/autoencoder_v2")/f"inpainting_{stamp}")
        labels.to_csv(run_dir/"split_manifest.csv",index=False)
        for name,frame in (("train_used",train_frame),("healthy_val_used",healthy_frame),("diagnostic_val_used",diagnostic_frame)):
            frame.to_csv(run_dir/f"{name}.csv",index=False)
        write_json(run_dir/"config.json",config)
        write_json(run_dir/"environment.json",{
            "torch":str(torch.__version__),"cuda":torch.version.cuda,
            "device":torch.cuda.get_device_name(0) if config["device"] == "cuda" else "CPU",
            "python":sys.version,"numpy":np.__version__,
        })
    device = torch.device(config["device"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = make_loader(train_frame,config,training=True,generator=generator)
    healthy_loader = make_loader(healthy_frame,config)
    diagnostic_loader = make_loader(diagnostic_frame,config,batch_size=1)
    model = InpaintingAutoencoder(config["base_channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda",enabled=config["amp"] and device.type == "cuda")
    state = {"start_epoch":1,"last_completed_epoch":0,"best_val_loss":float("inf"),
             "best_epoch":0,"epochs_without_improvement":0,"history":[]}
    if checkpoint:
        state = restore_training_checkpoint(checkpoint,model=model,optimizer=optimizer,
                                            scaler=scaler,train_loader_generator=generator)
    def save_state(epoch, improved=False):
        payload = build_training_checkpoint(
            epoch=epoch,model=model,optimizer=optimizer,scaler=scaler,
            best_val_loss=state["best_val_loss"],best_epoch=state["best_epoch"],
            epochs_without_improvement=state["epochs_without_improvement"],history=state["history"],
            experiment_config=config,train_loader_generator=generator,
        )
        payload["run_dir"] = str(run_dir)
        if improved:
            atomic_torch_save(payload,run_dir/"best_model.pt")
        atomic_torch_save(payload,run_dir/"last_checkpoint.pt")
        pd.DataFrame(state["history"]).to_csv(run_dir/"history.csv",index=False)
    if not checkpoint:
        save_state(0)
    scope = "full-validation" if len(diagnostic_frame) == int((labels.split == "val").sum()) else "validation-subset"
    print(f"V2 run: {run_dir}\nHealthy train={len(train_frame)}, healthy val={len(healthy_frame)}; "
          f"diagnostics={len(diagnostic_frame)} ({scope}); parameters={sum(p.numel() for p in model.parameters()):,}",flush=True)
    writer = SummaryWriter(str(run_dir/"tensorboard"),purge_step=state["start_epoch"] if checkpoint else None)
    interrupted = False
    try:
        for epoch in range(state["start_epoch"],args.epochs+1):
            if state["epochs_without_improvement"] >= config["patience"]:
                print("Early stopping counter already reached patience",flush=True)
                break
            train_loader.dataset.set_epoch(epoch)
            # Keep worker base seeds independent of previous validation calls.
            healthy_loader.generator.manual_seed(config["seed"])
            diagnostic_loader.generator.manual_seed(config["seed"])
            train_stats = healthy_epoch(model,train_loader,device,optimizer=optimizer,scaler=scaler,
                                        use_amp=config["amp"],visible_weight=config["visible_weight"])
            val_stats = healthy_epoch(model,healthy_loader,device,use_amp=config["amp"])
            val_loss = val_stats["masked_l1"]
            improved = val_loss < state["best_val_loss"]
            if improved:
                state.update(best_val_loss=val_loss,best_epoch=epoch,epochs_without_improvement=0)
            else:
                state["epochs_without_improvement"] += 1
            row = {"epoch":epoch,**{f"train_{k}":v for k,v in train_stats.items()},
                   "val_healthy_masked_l1":val_loss,"val_hidden_fraction":val_stats["hidden_fraction"],
                   "healthy_val_count":len(healthy_frame),
                   "healthy_val_scope":"full-healthy-validation" if len(healthy_frame) == int(((labels.split == "val") & (labels.level == 0)).sum()) else "bounded-healthy-validation",
                   "diagnostic_scope":scope,"diagnostic_count":0}
            if epoch == 1 or epoch % config["eval_every"] == 0 or epoch == args.epochs:
                frame,_ = evaluate_loader(model,diagnostic_loader,device,config,
                                           patterns=config["eval_patterns"],pattern_batch_size=config["pattern_batch_size"],
                                           use_amp=config["amp"])
                summary = summarize_scores(frame)
                # A distinct snapshot also preserves a diagnostic interrupted before checkpoint commit.
                snapshot = run_dir/f"validation_epoch_{epoch:04d}_{datetime.now(timezone.utc).strftime('%H%M%S_%f')}"
                snapshot.mkdir()
                frame.to_csv(snapshot/"scores.csv",index=False)
                write_json(snapshot/"metrics.json",{**summary,"scope":scope,"patterns":config["eval_patterns"]})
                row["diagnostic_count"] = len(frame)
                row["diagnostic_healthy_masked_l1"] = summary["healthy_masked_l1"]
                row["diagnostic_dr_masked_l1"] = summary["dr_positive_masked_l1"]
                for name,metrics in summary["scores"].items():
                    for metric in ("roc_auc","average_precision"):
                        row[f"val_{name}_{metric}"] = metrics[metric]
            state["history"].append(row)
            state["last_completed_epoch"] = epoch
            save_state(epoch,improved)
            for name,value in row.items():
                if isinstance(value,(float,int)):
                    writer.add_scalar(name,value,epoch)
            writer.flush()
            print(f"Epoch {epoch}: train masked L1={train_stats['masked_l1']:.6f}; "
                  f"healthy val={val_loss:.6f}; best epoch={state['best_epoch']}",flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted. Resume last_checkpoint.pt to restart after its last completed epoch.",flush=True)
    finally:
        writer.close()
    if interrupted:
        # Report committed state, even if the interrupt occurred during validation.
        committed = load_training_checkpoint(run_dir/"last_checkpoint.pt")
        state.update(last_completed_epoch=committed["last_completed_epoch"],
                     best_epoch=committed["best_epoch"],
                     best_val_loss=committed["best_val_healthy_loss"])
    write_json(run_dir/"latest_status.json",{
        "interrupted":interrupted,"last_completed_epoch":state["last_completed_epoch"],
        "best_epoch":state["best_epoch"],"best_healthy_val_masked_l1":state["best_val_loss"],
        "peak_cuda_allocated_gib":torch.cuda.max_memory_allocated(device)/2**30 if device.type == "cuda" else None,
        "peak_cuda_reserved_gib":torch.cuda.max_memory_reserved(device)/2**30 if device.type == "cuda" else None,
        "test_evaluated":False,
    })
    return run_dir


if __name__ == "__main__":
    main()
