"""Run the frozen V4 representation study on the pinned inner patient partition."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.retinal_metric_representation import MODELS, extract, run_path
from src.retinal_metric_representation_eval import centered_probe, score
from src.retinal_metric_representation_plots import centering_figure, nonlinear, plot
from src.retinal_metric_representation_summary import readout_contrasts, summarize
from src.retinal_metric_geometry import geometry_pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("extract", "score", "summarize", "centered", "contrasts", "plot", "nonlinear",
                                 "centering-figure", "geometry-pilot"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, help="Select pending extraction or scoring models")
    parser.add_argument("--resume", action="store_true", help="Continue the matched geometric pilot")
    args = parser.parse_args()
    if args.models and args.stage not in ("extract", "score"):
        parser.error("--models applies only to extraction or scoring")
    if args.resume and args.stage != "geometry-pilot":
        parser.error("--resume applies only to the geometric pilot")
    out = run_path(args.run_name)
    if args.stage in ("extract", "score"):
        run = extract if args.stage == "extract" else score
        run(out, tuple(dict.fromkeys(args.models or MODELS)))
    elif args.stage == "geometry-pilot":
        geometry_pilot(out, resume=args.resume)
    else:
        {"summarize": summarize, "centered": centered_probe, "contrasts": readout_contrasts,
         "plot": plot, "nonlinear": nonlinear, "centering-figure": centering_figure}[args.stage](out)


if __name__ == "__main__":
    main()
