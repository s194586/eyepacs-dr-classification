"""Regenerate the presentation from aggregate evidence alone."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/representation_learning"
COLORS = {"V17-AUG": "#136d9d", "V19-A": "#bd5421", "V19-B": "#087767"}
INK = "#162e44"
MODES = ("direct", "probe")


def save(fig, path):
    fig.savefig(path, metadata={"Date": None}, bbox_inches="tight", pad_inches=.25)
    plt.close(fig)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")


def rankings(out, metrics):
    data = pd.read_csv(DATA / "curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle("Referable DR  /  selection · 405 positive eyes of 2,090", weight="bold")
    for row, mode in enumerate(MODES):
        for col, (key, xlabel, ylabel, metric) in enumerate([
            ("tpr", "False positive rate", "True positive rate", "roc_auc"),
            ("precision", "Recall", "Precision", "ap"),
        ]):
            ax = axes[row, col]
            ax.set(title=f"{mode.title()}   /   {'ROC' if col == 0 else 'Precision–recall'}",
                   xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1.02))
            ax.grid(color="#e0e8ed")
            ax.set_axisbelow(True)
            ax.plot([0, 1], [0, 1] if col == 0 else [405 / 2090] * 2, ":", color="#657380")
            for (name, color), style in zip(COLORS.items(), ["--", "-.", "-"], strict=True):
                subset = data[(data.model == name) & (data.readout == mode)]
                value = metrics.loc[(mode, name), metric]
                ax.plot(subset.x, subset[key], style, lw=2, color=color, label=f"{name}   {value:.3f}")
            ax.legend(framealpha=1, edgecolor="none", loc="lower right" if col == 0 else "lower left",
                      title="ROC-AUC" if col == 0 else "AP")
    save(fig, out / "ranking.svg")


def matrices(out, metrics):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    fig.suptitle("Selection at 0.50  /  eye counts and row percentages", weight="bold")
    for row, mode in enumerate(MODES):
        for col, name in enumerate(COLORS):
            ax = axes[row, col]
            m = metrics.loc[(mode, name), ["tn", "fp", "fn", "tp"]].to_numpy(int).reshape(2, 2)
            pct = m / m.sum(1, keepdims=True)
            ax.set(xlim=(-.5, 1.5), ylim=(1.5, -.5))
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["DR0–1", "DR2+"],
                   yticklabels=["DR0–1", "DR2+"], title=f"{name}  ·  {mode}")
            if row:
                ax.set_xlabel("Predicted")
            if col == 0:
                ax.set_ylabel("Observed")
            for i, j in np.ndindex(2, 2):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color=plt.cm.Blues(pct[i, j])))
                ax.text(j, i, f"{m[i, j]:,}\n{pct[i, j]:.1%}", ha="center", va="center",
                        color="white" if pct[i, j] > .6 else INK, fontsize=13)
    save(fig, out / "confusion.svg")


def contrasts(out):
    data = pd.read_csv(DATA / "paired_intervals.csv")
    fig, ax = plt.subplots(figsize=(10.5, 4.5), layout="constrained")
    ax.axvline(0, color=INK, lw=1, ls=":")
    labels = []
    for mode in MODES:
        for left, right in [("V19-A", "V19-B"), ("V17-AUG", "V19-A"), ("V17-AUG", "V19-B")]:
            r = data[(data.left == left) & (data.right == right) &
                     (data.left_readout == mode) & (data.metric == "roc_auc")].iloc[0]
            y = len(labels)
            ax.plot([r.lower, r.upper], [y, y], lw=3, color=COLORS[right])
            ax.scatter(r.delta, y, color=COLORS[right], s=70)
            ax.text(.036, y, f"{r.delta:+.4f}   [{r.lower:+.4f}, {r.upper:+.4f}]", va="center")
            labels.append(f"{mode.title()}    {right} − {left}")
    ax.set(yticks=range(6), yticklabels=labels, xlim=(-.026, .079), xticks=np.arange(-2, 4) / 100,
           ylim=(5.65, -.65), xlabel="Difference in selection ROC-AUC")
    ax.set_title("DR2+   /   paired 95% intervals · 2,000 patient draws", weight="bold", pad=18)
    ax.axhline(2.5, color="#d5dfe6", lw=1)
    save(fig, out / "differences.svg")


def render(out):
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(DATA / "metrics.csv").set_index(["readout", "model"])
    lines = ["# Referable DR on development selection", "",
             "Single eyes, seed 11042. Positive class metrics at 0.50. Counts are eyes.", "",
             "| Readout | Model | ROC-AUC | AP | F1 | Precision | Recall | Specificity | TN | FP | FN | TP |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        for name, row in metrics.loc[mode].iterrows():
            cells = [mode, name] + [f"{row[k]:.4f}" for k in
                                    ("roc_auc", "ap", "f1", "precision", "recall", "specificity")]
            cells.extend(str(int(row[k])) for k in ("tn", "fp", "fn", "tp"))
            lines.append("| " + " | ".join(cells) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "representation",
                         "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 11}):
        rankings(out, metrics)
        matrices(out, metrics)
        contrasts(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "generated/representation_learning")
    render(cli.parse_args().out)
