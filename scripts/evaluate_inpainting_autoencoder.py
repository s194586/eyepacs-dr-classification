"""Evaluate V2 on patient-separated validation only, with full masked coverage."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))

from src.autoencoder_checkpoint import load_training_checkpoint
from src.inpainting_anomaly import MASK_SCHEDULES, STRIDE_ALIGNED_OFFSETS
from src.inpainting_autoencoder_model import InpaintingAutoencoder
from src.inpainting_experiment import (
    ARCHITECTURE, SCORE_NAMES, bounded_subset, evaluate_loader, load_splits,
    make_loader, new_output, project_path, sha256_file, split_digest,
    summarize_scores, write_json,
)
from src.inpainting_visualization import save_inpainting_example
from src.scoring_visualization import (
    save_binary_distributions, save_pr_curves, save_roc_curves, save_severity_distributions,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--preset",choices=("quick","comprehensive"),default="quick")
    p.add_argument("--patterns",type=int,help="Override preset: positive multiple of 4")
    p.add_argument("--mask-schedule", choices=MASK_SCHEDULES, default="original",
                   help="Opt into fixed stride-aligned offsets with 16 patterns")
    p.add_argument("--pattern-batch-size",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--max-validation-samples",type=int,help="0=full; defaults: quick=128, comprehensive=0")
    p.add_argument("--num-workers",type=int,default=2)
    p.add_argument("--device",choices=("auto","cuda","cpu"),default="auto")
    p.add_argument("--amp",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--examples-per-level",type=int,default=1)
    p.add_argument("--heatmap-vmax",type=float,default=.15)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    patterns = args.patterns if args.patterns is not None else (4 if args.preset == "quick" else 16)
    limit = args.max_validation_samples if args.max_validation_samples is not None else (128 if args.preset == "quick" else 0)
    if patterns <= 0 or patterns % 4 or args.pattern_batch_size <= 0 or args.batch_size <= 0:
        raise ValueError("Use positive pattern/batch counts; patterns must be a multiple of four")
    if args.mask_schedule == "stride-aligned" and patterns != 16:
        raise ValueError("The stride-aligned mask schedule requires 16 patterns")
    if limit < 0 or args.num_workers < 0 or args.examples_per_level < 0 or args.heatmap_vmax <= 0:
        raise ValueError("Invalid subset/worker/example count or heatmap scale")
    path = project_path(args.checkpoint)
    checkpoint = load_training_checkpoint(path)
    config = checkpoint["experiment_config"].copy()
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("Expected a V2 inpainting checkpoint")
    if args.mask_schedule == "stride-aligned" and config["patch_size"] != 32:
        raise ValueError("The stride-aligned mask schedule requires 32-pixel masks")
    if sha256_file(config["labels_csv"]) != config["labels_sha256"]:
        raise ValueError("Labels changed since training")
    labels = load_splits(config)
    if split_digest(labels) != config["split_sha256"]:
        raise ValueError("Split changed since training")
    validation = labels[labels.split == "val"].copy()
    used = bounded_subset(validation,limit,config["seed"])
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config.update(device=device.type,num_workers=args.num_workers)
    model = InpaintingAutoencoder(config["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader(used,config,batch_size=args.batch_size)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    suffix = "_stride_aligned" if args.mask_schedule == "stride-aligned" else ""
    output = new_output(args.output_dir or path.parent/f"validation_{args.preset}{suffix}_{stamp}")
    print(f"Validation {'subset' if len(used)<len(validation) else 'full'}: {len(used)}/{len(validation)} images; "
          f"{patterns} patterns, {patterns//4} measurements per retinal pixel",flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    scores,examples = evaluate_loader(model,loader,device,config,patterns=patterns,
                                      pattern_batch_size=args.pattern_batch_size,use_amp=args.amp,
                                      examples_per_level=args.examples_per_level,mask_schedule=args.mask_schedule)
    scores.to_csv(output/"scores.csv",index=False)
    used.to_csv(output/"validation_used.csv",index=False)
    report = {**summarize_scores(scores),"scope":"validation-subset" if len(used)<len(validation) else "full-validation",
              "full_validation_count":len(validation),"patterns":patterns,"mask_groups":4,
              "pattern_batch_size":args.pattern_batch_size,"image_batch_size":args.batch_size,
              "checkpoint":str(path),"checkpoint_sha256":sha256_file(path),
              "checkpoint_epoch":checkpoint["last_completed_epoch"],
              "checkpoint_selection":"healthy validation masked L1" if path.name == "best_model.pt" else "explicitly supplied checkpoint",
              "heatmap_vmax":args.heatmap_vmax,"test_evaluated":False,
              "peak_cuda_allocated_gib":torch.cuda.max_memory_allocated(device)/2**30 if device.type == "cuda" else None,
              "peak_cuda_reserved_gib":torch.cuda.max_memory_reserved(device)/2**30 if device.type == "cuda" else None}
    if args.mask_schedule == "stride-aligned":
        report.update(mask_schedule=args.mask_schedule, cycle_offsets_yx=STRIDE_ALIGNED_OFFSETS)
    write_json(output/"metrics.json",report)
    names = list(SCORE_NAMES)
    y = scores.binary_label.to_numpy()
    if len(set(y)) == 2:
        save_roc_curves(y,scores,names,{n:report["scores"][n]["roc_auc"] for n in names},output/"roc.png")
        save_pr_curves(y,scores,names,{n:report["scores"][n]["average_precision"] for n in names},float(y.mean()),output/"pr.png")
        save_binary_distributions(y,scores,names,output)
    save_severity_distributions(scores.level.to_numpy(),scores,names,output)
    for example in examples:
        name = example["metadata"]["image"]
        save_inpainting_example(example,output/"examples"/f"{name}.png",args.heatmap_vmax)
        # Store coverage/NaNs to make the visualizations independently auditable.
        np.savez_compressed(output/"examples"/f"{name}_maps.npz",
                            residual=example["anomaly_map"].numpy(),coverage=example["coverage"].numpy())
    print(f"Saved validation report: {output}",flush=True)
    return output


if __name__ == "__main__":
    main()
