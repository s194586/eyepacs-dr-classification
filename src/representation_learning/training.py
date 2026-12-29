"""Terminal recipes only. No checkpoint selection or held-out scoring."""
import hashlib
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from src.retinal_metric_losses import supervised_contrastive
from .augmentation import enhance
from .data import batches, paths_for, sample_schedule
from .model import Network, RECIPE, THRESHOLDS, digest


def factor(i):
    warmup = RECIPE["warmup"]
    if i < warmup:
        return (i + 1) / warmup
    phase = math.pi * (i - warmup) / (RECIPE["horizon"] - warmup)
    return .15 + .85 * (1 + math.cos(phase)) / 2


def objective(name, projection, logits, grades, batch_size):
    if name in THRESHOLDS:
        target = (grades[:, None] >= grades.new_tensor(THRESHOLDS[name])).float()
        terms = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return terms.sum() / (batch_size * target.shape[1])
    if name.startswith("V11.1"):
        loss = F.cross_entropy(logits, grades)
        if name == "V11.1-SupCon":
            loss = loss + RECIPE["supcon_weight"] * supervised_contrastive(
                projection, grades, RECIPE["temperature"])
        return loss
    if name == "V18":
        grades = (grades - 1).clamp_min(0)
    return F.cross_entropy(logits, grades, reduction="sum") / batch_size


def transform(name, x, mask, seed, index):
    if name.startswith(("V11.1", "V15")):
        gen = torch.Generator(device=x.device).manual_seed(seed + 90000 + index)
        gain = .94 + .12 * torch.rand((len(x), 1, 1, 1), generator=gen, device=x.device)
        return (gain * x).clamp_(0, 1).contiguous(memory_format=torch.channels_last), mask
    return enhance(x, mask, seed, index)[:2]


def train(name, seed, fit, images, initialization, output):
    if seed not in RECIPE["seeds"] or (not name.startswith(("V11.1", "V15")) and seed != 11042):
        raise ValueError("Seed outside the historical recipe")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires CUDA BF16")
    if Path(output).exists():
        raise FileExistsError(output)
    counts = RECIPE["balanced_grades" if name == "V17-BAL" else "batch_grades"]
    plan = sample_schedule(fit, counts, RECIPE["updates"], seed + 3)
    paths = paths_for(fit, images)
    labels = fit.level.to_numpy()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    legacy = name.startswith("V11.1")
    if legacy:
        torch.manual_seed(seed)
    net = Network(name, seed, initialization).to("cuda", memory_format=torch.channels_last)
    groups = [{"params": module.parameters(), "lr": RECIPE[key]} for module, key in
              ((net.encoder, "encoder_lr"), (net.projection, "head_lr"), (net.classifier, "head_lr"))]
    opt = torch.optim.AdamW(groups, fused=True, weight_decay=RECIPE["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    if not legacy:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    micro = RECIPE["microbatch"]
    # V11.1 computes the projection and contrastive denominator over all 20 eyes.
    chunk = sum(counts) if legacy else micro
    for i, (rgb, field) in enumerate(batches(paths, plan, "cuda")):
        y = torch.as_tensor(labels[plan[i]], device="cuda")
        x, mask = transform(name, rgb, field, seed, i)
        opt.zero_grad(set_to_none=True)
        for pixels, region, grades in zip(x.split(chunk), mask.split(chunk), y.split(chunk), strict=True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, z, logits = net(pixels, region, micro)
            loss = objective(name, z, logits, grades, len(y))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), RECIPE["clip_norm"], error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{len(plan)}", flush=True)
    contract = dict(model=name, config=dict(RECIPE, seed=seed),
                    schedule_sha256=hashlib.sha256(plan.astype("<i8").tobytes()).hexdigest())
    with Path(output).open("xb") as file:
        torch.save(dict(contract=contract, update=len(plan), network=net.state_dict()), file)
    print(digest(output))
