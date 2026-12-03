"""Reproducible plots and matched preprocessing examples from a completed V4 run."""

from __future__ import annotations

import os
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.inpainting_experiment import PROJECT_ROOT
from src.retinal_metric_data import GRADES, EyeCache, preprocessing


GRADE_COLORS = ("#445C72", "#148879", "#D47D32", "#A45782", "#9E353E")
ARM_COLORS = {"B": "#447891", "C": "#008477", "D": "#BD6432",
              "B_triplet": "#8065A3", "C_clahe": "#A44157"}
ARM_LABELS = {"A": "A · frozen encoder", "B": "B · frozen + SupCon", "C": "C · fine-tuned SupCon",
              "D": "D · cross-entropy", "B_triplet": "B · semi-hard triplet", "C_clahe": "C · Lab CLAHE",
              "A_clahe_shift": "A · CLAHE at inference"}


def _plots(pyplot, count, title):
    columns = min(3, count)
    rows = (count + columns - 1) // columns
    fig, grid = pyplot.subplots(rows, columns, squeeze=False, figsize=(4.1 * columns, 3.65 * rows), layout="constrained")
    fig.suptitle(title, x=.025, ha="left", weight="bold", fontsize=15)
    for ax in grid.flat[count:]:
        ax.set_visible(False)
    return fig, list(grid.flat)[:count]


def _save(pyplot, fig, output):
    fig.savefig(output, dpi=175, facecolor="white")
    pyplot.close(fig)


def _pca(pyplot, out, paths, frames):
    fig, axes = _plots(pyplot, len(paths), "Evaluation embeddings by DR grade")
    for ax, (arm, path) in zip(axes, paths.items(), strict=True):
        labels = frames[arm].level.to_numpy()
        with np.load(path / "evaluation_embeddings.npz") as file:
            pca, variance = file["pca_coordinates"], file["pca_variance"]
        for grade, color in zip(GRADES, GRADE_COLORS, strict=True):
            use = labels == grade
            ax.scatter(pca[use, 0], pca[use, 1], s=10, c=color, alpha=.30 if grade == 0 else .7,
                       linewidths=0, label=f"DR{grade}")
        ax.set_title(ARM_LABELS[arm], loc="left")
        ax.set_xlabel(f"PC1 ({variance[0]:.1%} of training variance)")
        ax.set_ylabel(f"PC2 ({variance[1]:.1%})")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, ncols=5, loc="outside lower center", frameon=False)
    _save(pyplot, fig, out / "pca_by_grade.png")


def _confusions(pyplot, out, paths, tables):
    fig, axes = _plots(pyplot, len(paths), "Five-grade linear-probe confusion matrices")
    data = tables.loc[tables.cohort.eq("all") & tables["head"].eq("probe")]
    for ax, arm in zip(axes, paths, strict=True):
        counts = data.loc[data.arm.eq(arm)].sort_values("true_grade")[[f"pred_{k}" for k in GRADES]].to_numpy()
        values = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
        for r, c in np.ndindex(counts.shape):
            ax.text(c, r, f"{values[r,c]:.0%}\n{counts[r,c]}", ha="center", va="center", fontsize=7,
                    color="white" if values[r, c] > .55 else "#1b2f3a")
        ax.set_title(ARM_LABELS[arm], loc="left")
        ax.set_xticks(GRADES, GRADES)
        ax.set_yticks(GRADES, GRADES)
        ax.set(xlabel="Predicted grade", ylabel="Original grade")
    _save(pyplot, fig, out / "probe_confusions.png")


def _distances(pyplot, out, paths, tables):
    fig, axes = _plots(pyplot, len(paths), "Median cross-patient cosine dissimilarity")
    cap = tables["median"].max()
    for ax, arm in zip(axes, paths, strict=True):
        matrix = np.zeros((5, 5))
        for row in tables.loc[tables.arm.eq(arm)].itertuples(index=False):
            matrix[row.first_grade, row.second_grade] = matrix[row.second_grade, row.first_grade] = row.median
        image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=cap)
        for r, c in np.ndindex(matrix.shape):
            ax.text(c, r, f"{matrix[r,c]:.3f}", ha="center", va="center", fontsize=8,
                    color="#17282d" if matrix[r, c] > cap * .7 else "white")
        ax.set_title(ARM_LABELS[arm], loc="left")
        ax.set_xticks(GRADES, GRADES)
        ax.set_yticks(GRADES, GRADES)
    fig.colorbar(image, ax=axes, location="right", shrink=.6, label="Cosine dissimilarity")
    _save(pyplot, fig, out / "grade_distances.png")


def _training(pyplot, root, out, paths, warmup):
    fig, axes = pyplot.subplots(1, 3, figsize=(12.1, 4.1), layout="constrained")
    fig.suptitle("Training curves and CUDA allocator peaks", x=.025, ha="left", weight="bold", fontsize=15)
    for arm in paths:
        file = root / "arms" / arm / "training_curves.csv"
        if not file.is_file():
            continue
        values = pd.read_csv(file)
        color = ARM_COLORS[arm]
        gap = values.different_grade_distance - values.same_grade_cross_patient_distance
        for ax, series in zip(axes, (values.loss, gap, values.peak_reserved_gib), strict=True):
            ax.plot(values["update"], series, color=color, label=ARM_LABELS[arm], linewidth=1.2, alpha=.9)
    titles = ("Configured loss", "Different-grade minus within-grade distance", "Peak CUDA reserved (GiB)")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Optimizer update")
        ax.axvline(warmup, ls="--", color="#6e757a", lw=.9)
        ax.grid(axis="y", alpha=.2)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, ncols=3, loc="outside lower center", frameon=False)
    _save(pyplot, fig, out / "training_curves_and_cuda.png")


def _preprocessing(pyplot, root, out, cfg, frame):
    cache = EyeCache(root)
    selected = frame.groupby("level").sample(n=1, random_state=cfg["seed"]).sort_values("level")
    selected.to_csv(out / "preprocessing_eyes.csv", index=False)
    fig, axes = pyplot.subplots(len(selected), 4, figsize=(8.6, 9.1), layout="constrained")
    fig.suptitle("Matched raw RGB and Lab CLAHE", x=.025, ha="left", weight="bold", fontsize=15)
    for i, row in enumerate(selected.itertuples(index=False)):
        rgb, field = cache.read(row.image)
        clahe = preprocessing(rgb, field, "clahe", cfg)
        center = np.s_[160:352, 160:352]
        tiles = (rgb, clahe, rgb[center], clahe[center])
        labels = ("Raw RGB", "Lab CLAHE", "Raw detail", "CLAHE detail")
        for ax, tile, label in zip(axes[i], tiles, labels, strict=True):
            ax.imshow(tile)
            ax.set(xticks=[], yticks=[])
            if i == 0:
                ax.set_title(label, fontsize=9)
        axes[i, 0].set_ylabel(f"DR{row.level}\n{row.image}", fontsize=8)
    _save(pyplot, fig, out / "matched_preprocessing.png")


def save_figures(root, out, paths, frames, confusions, distances, cfg):
    """Use the installed Matplotlib or the repository-local optional plot dependencies."""
    plot_vendor = PROJECT_ROOT / "results/retinal_metric_plot_vendor"
    if plot_vendor.is_dir():
        sys.path.append(str(plot_vendor))
    with TemporaryDirectory(prefix="eyepacs_v4_plot_") as folder:
        os.environ.setdefault("MPLCONFIGDIR", folder)
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot

        pyplot.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
        _pca(pyplot, out, paths, frames)
        _confusions(pyplot, out, paths, confusions)
        _distances(pyplot, out, paths, distances)
        _training(pyplot, root, out, paths, cfg["warmup_updates"])
        _preprocessing(pyplot, root, out, cfg, next(iter(frames.values())))
