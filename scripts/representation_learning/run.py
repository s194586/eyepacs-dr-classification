"""Run from the repository root with python -m scripts.representation_learning.run."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from src.representation_learning.data import cohorts, collect, paths_for
from src.representation_learning.metrics import paired, summary
from src.representation_learning.model import MODELS, RECIPE, digest, load_model
from src.representation_learning.readouts import direct, fit_probe, linear, load_probe
from src.representation_learning.training import train


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("predict", "evaluate", "fit-probe", "train"):
        p = commands.add_parser(name)
        p.add_argument("--model", choices=MODELS, required=True)
        if name != "predict":
            p.add_argument("--rosters", type=Path, required=True, help="fit.csv and selection.csv")
            p.add_argument("--images", type=Path, required=True)
            p.add_argument("--historical", action="store_true", help="Require original roster digests")
        if name != "train":
            p.add_argument("--weights", type=Path, required=True)
            p.add_argument("--sha", help="Expected checkpoint SHA-256 for a local reproduction")
            p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if name in ("predict", "evaluate"):
            p.add_argument("--probe", type=Path)
            p.add_argument("--probe-sha")
        else:
            p.add_argument("--output", type=Path, required=True)
        if name == "predict":
            p.add_argument("images", type=Path, nargs="+", help="Authorized images in output order")
        if name == "evaluate":
            p.add_argument("--against", choices=MODELS, help="Reference for paired DR2+ differences")
            p.add_argument("--against-weights", type=Path)
            p.add_argument("--against-sha")
            p.add_argument("--against-probe", type=Path)
            p.add_argument("--against-probe-sha")
        if name == "fit-probe":
            p.add_argument("--five", action="store_true", help="V15 five-grade and early readouts")
        if name == "train":
            p.add_argument("--seed", type=int, choices=RECIPE["seeds"], default=11042)
            p.add_argument("--initialization", type=Path, required=True)
    return cli


def infer(net, paths, device, probe):
    d, logits = collect(net, paths, device)
    p, score = direct(net.name, logits)
    paths_out = {"direct": (p, score, logits[:, 1] - logits[:, 0] if p.shape[1] == 5 else None)}
    if probe is not None:
        paths_out["probe"] = linear(probe, d)
    return paths_out


def main():
    args = parser().parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command != "predict":
        frames = cohorts(args.rosters, args.historical)
        fit, selection = frames["fit"], frames["selection"]
    if args.command == "train":
        return train(args.model, args.seed, fit, args.images, args.initialization, args.output)
    net = load_model(args.model, args.weights, args.sha, args.device)
    if args.command == "fit-probe":
        descriptors, _ = collect(net, paths_for(fit, args.images), args.device)
        fitted = fit_probe(descriptors, fit.level.to_numpy(), net.checksum, args.five)
        with args.output.open("xb") as file:
            np.savez(file, **fitted)
        print(digest(args.output))
        return
    probe = load_probe(net, args.probe, args.probe_sha) if args.probe else None
    if args.command == "predict":
        outputs = infer(net, args.images, args.device, probe)
        for i in range(len(args.images)):
            print(json.dumps({k: {"probabilities": p[i].tolist(), "DR2plus": float(s[i])}
                              for k, (p, s, _) in outputs.items()}, allow_nan=False))
        return
    paths = paths_for(selection, args.images)
    outputs = infer(net, paths, args.device, probe)
    grades = selection.level.to_numpy()
    result = {k: summary(grades, s, p, early) for k, (p, s, early) in outputs.items()}
    if args.against:
        if not args.against_weights or bool(args.probe) != bool(args.against_probe):
            raise ValueError("Supply the reference weights and match probe availability")
        other = load_model(args.against, args.against_weights, args.against_sha, args.device)
        ref = load_probe(other, args.against_probe, args.against_probe_sha) if args.against_probe else None
        baseline = infer(other, paths, args.device, ref)
        if args.probe and baseline["probe"][0].shape != outputs["probe"][0].shape:
            raise ValueError("Match probe class sets before comparing models")
        result["paired_DR2plus"] = {k: paired(grades, selection.patient_id.to_numpy(),
                                             baseline[k][1], outputs[k][1]) for k in outputs}
    print(json.dumps(dict(model=args.model, reference=args.against, eyes=len(paths),
                          selection=result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
