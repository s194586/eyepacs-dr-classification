"""Visualizations for the frozen representation study and its fixed inner cohorts."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from src.inpainting_experiment import PROJECT_ROOT, write_json
from src.retinal_metric_data import GRADES
from src.retinal_metric_evaluation import train_pca
from src.retinal_metric_plots import GRADE_COLORS
from src.retinal_metric_representation import MODELS, STUDY, open_study
from src.retinal_metric_representation_eval import load_blocks, nearest, normalized_descriptors


PALETTE = dict(zip(GRADES, GRADE_COLORS, strict=True))
NONLINEAR_CASES = (("C1200", "pooled768"), ("C1200", "projection256"),
                   ("C10000", "pooled768"), ("D6000", "pooled768"))


def plotting(temp):
    os.environ.setdefault("MPLCONFIGDIR", str(temp))
    vendor = PROJECT_ROOT / "results/retinal_metric_plot_vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.append(str(vendor))
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    pyplot.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return pyplot


def save(pyplot, fig, output):
    fig.savefig(output, dpi=160, facecolor="white")
    pyplot.close(fig)


def _panels(pyplot, count, title, *, columns=3):
    fig, grid = pyplot.subplots((count + columns - 1) // columns, columns, squeeze=False,
                                figsize=(4.2 * columns, 3.55 * ((count + columns - 1) // columns)),
                                layout="constrained")
    fig.suptitle(title, x=.03, ha="left", weight="bold", fontsize=14)
    for ax in grid.flat[count:]:
        ax.set_visible(False)
    return fig, list(grid.flat)[:count]


def _scatter(ax, xy, labels):
    for grade in GRADES:
        on = labels == grade
        ax.scatter(xy[on, 0], xy[on, 1], s=9, alpha=.25 if grade == 0 else .7,
                   color=PALETTE[grade], label=f"DR{grade}", linewidths=0, rasterized=True)


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(6, len(labels)), frameon=False)


def _pca(pyplot, root, out, model, names, labels):
    fig, axes = _panels(pyplot, len(names), f"{model} · Inner development PCA fitted on training")
    with np.load(root / "scored" / model / "pca.npz", allow_pickle=False) as data:
        for ax, name in zip(axes, names, strict=True):
            variance = data[f"{name}_variance"]
            _scatter(ax, data[name], labels)
            ax.set(title=name, xlabel=f"PC1 ({variance[0]:.1%} training variance)", ylabel=f"PC2 ({variance[1]:.1%})")
    _legend(fig, axes[0])
    save(pyplot, fig, out / f"pca_{model}.png")


def _matrix(pyplot, out, model, names, table, *, confusion):
    title = "Linear-probe confusion" if confusion else "Median cross-patient cosine distance"
    fig, axes = _panels(pyplot, len(names), f"{model} · {title}")
    cap = 1.0 if confusion else table["median"].max()
    for ax, name in zip(axes, names, strict=True):
        rows = table.loc[table.representation.eq(name)]
        if confusion:
            matrix = rows.sort_values("grade")[[f"pred_{g}" for g in GRADES]].to_numpy()
            values = matrix / matrix.sum(axis=1, keepdims=True)
        else:
            values = np.zeros((5, 5))
            for row in rows.itertuples(index=False):
                values[row.first_grade, row.second_grade] = values[row.second_grade, row.first_grade] = row.median
        image = ax.imshow(values, cmap="Blues" if confusion else "viridis", vmin=0, vmax=cap)
        for i, j in np.ndindex(values.shape):
            value = values[i, j]
            label = f"{value:.0%}\n{matrix[i,j]}" if confusion else f"{value:.4f}"
            light = value > .55 if confusion else value < cap * .7
            ax.text(j, i, label, ha="center", va="center", fontsize=7, color="white" if light else "#192732")
        ax.set(title=name, xticks=GRADES, yticks=GRADES,
               xlabel="Predicted DR grade" if confusion else "DR grade", ylabel="Observed DR grade")
    fig.colorbar(image, ax=axes, location="right", shrink=.7)
    save(pyplot, fig, out / f"{'confusions' if confusion else 'distances'}_{model}.png")


def _spectra(pyplot, root, out, model, names):
    fig, axes = _panels(pyplot, 2, f"{model} · Embedding covariance spectra", columns=2)
    with np.load(root / "scored" / model / "spectra.npz", allow_pickle=False) as data:
        for axis, split in zip(axes, ("fit", "dev"), strict=True):
            for name in names:
                eigen = data[f"{name}_{split}"]
                if eigen.sum() > 0:
                    axis.loglog(np.arange(1, len(eigen) + 1), (eigen / eigen.sum()).clip(min=1e-14), label=name)
            axis.set(title="Training fit" if split == "fit" else "Inner development",
                     xlabel="Component index", ylabel="Fraction of covariance trace", ylim=(1e-11, 1))
            axis.grid(alpha=.2)
    _legend(fig, axes[0])
    save(pyplot, fig, out / f"spectra_{model}.png")


def _trajectories(pyplot, root, out):
    summary = root / "summary"
    rank = pd.read_csv(summary / "rank.csv").query("split == 'dev' and model != 'A'")
    metrics = pd.read_csv(summary / "metrics.csv").query("head == 'probe' and endpoint == 'dr0_vs_dr1_to_4' and model != 'A'")
    for table in (rank, metrics):
        table["arm"] = table.model.str[0]
        table["update"] = table.model.str[1:].astype(int)
    fig, axes = _panels(pyplot, 2, "Development effective rank by checkpoint", columns=2)
    for ax, (arm, table) in zip(axes, rank.groupby("arm"), strict=True):
        for name, case in table.groupby("representation", sort=False):
            ax.plot(case["update"], case.effective_rank, "o-", label=name)
        ax.set(title="SupCon C" if arm == "C" else "Cross-entropy D", xlabel="Optimizer update", ylabel="Effective rank")
        ax.grid(alpha=.2)
    _legend(fig, axes[0])
    save(pyplot, fig, out / "effective_rank_by_update.png")

    history = pd.read_csv(STUDY / "summaries/C010000_D010000/training_history.csv")
    fig, grid = pyplot.subplots(2, 2, figsize=(10.5, 6.7), sharex=True, layout="constrained")
    fig.suptitle("Training loss and development linear-probe macro F1", x=.025, ha="left", weight="bold")
    limits = (max(0, metrics.macro_f1.min() - .02), min(1, metrics.macro_f1.max() + .02))
    for column, arm in enumerate(("C", "D")):
        recent = history.loc[history.arm.eq(arm)]
        grid[0, column].plot(recent["update"], recent.loss_ema, color="#304e69", linewidth=1)
        grid[0, column].set(title="SupCon C" if arm == "C" else "Cross-entropy D", ylabel="Loss (EMA)")
        for name, case in metrics.loc[metrics.arm.eq(arm)].groupby("representation", sort=False):
            grid[1, column].plot(case["update"], case.macro_f1, "o-", label=name)
        grid[1, column].set(xlabel="Optimizer update", ylabel="Macro F1", ylim=limits)
    for ax in grid.flat:
        ax.grid(alpha=.2)
    _legend(fig, grid[1, 0])
    save(pyplot, fig, out / "loss_vs_development.png")


def _per_grade(pyplot, root, out):
    data = pd.read_csv(root / "summary/per_grade.csv").query("head == 'probe'")
    cases = (("C1200", "pooled768"), ("C1200", "projection256"), ("D1200", "pooled768"), ("D6000", "pooled768"))
    fig, axes = _panels(pyplot, 3, "Grade-specific linear-probe performance")
    for ax, metric in zip(axes, ("precision", "recall", "f1"), strict=True):
        for key, name in cases:
            table = data.loc[data.model.eq(key) & data.representation.eq(name)]
            ax.plot(table.grade, table[metric], "o-", label=f"{key} {name}")
        ax.set(title=metric.title(), xticks=GRADES, xlabel="DR grade", ylim=(0, 1))
        ax.grid(alpha=.2)
    _legend(fig, axes[0])
    save(pyplot, fig, out / "per_grade_precision_recall_f1.png")


def _neighbors(pyplot, root, out, fit, dev, cache, seed):
    rng = np.random.default_rng(seed)
    queries = np.r_[rng.choice(np.flatnonzero(dev.level.eq(0)), 2, replace=False),
                    rng.choice(np.flatnonzero(dev.level.eq(1)), 4, replace=False)]
    fit_blocks = load_blocks(root, "C1200", "fit")
    dev_blocks = load_blocks(root, "C1200", "dev")
    names = ("pooled768", "projection256")
    matches = []
    for name in names:
        train_z, dev_z = normalized_descriptors(fit_blocks, dev_blocks, name, seed)
        indices, affinity = nearest(train_z, dev_z[queries], 1)
        matches.append((indices[:, 0], affinity[:, 0]))
    fig, axes = pyplot.subplots(len(queries), 3, figsize=(8.1, 14), layout="constrained")
    fig.suptitle("C1200 · DR0 and DR1 nearest training eyes", x=.03, ha="left", weight="bold")
    records = []
    for i, query in enumerate(queries):
        eye = dev.iloc[query]
        peers = [fit.iloc[indices[i]] for indices, _ in matches]
        for j, (ax, row) in enumerate(zip(axes[i], (eye, *peers), strict=True)):
            ax.imshow(cache.read(row.image)[0])
            ax.set_axis_off()
            column = "Development query" if j == 0 else names[j - 1]
            cosine = f" · cosine {matches[j - 1][1][i]:.4f}" if j else ""
            ax.set_title(f"{column}\nDR{row.level} · {row.image}{cosine}", fontsize=8)
            records.append({"query": eye.image, "query_grade": eye.level, "column": column,
                            "eye": row.image, "grade": row.level, "cosine": matches[j - 1][1][i] if j else np.nan})
    pd.DataFrame(records).to_csv(out / "nearest_neighbor_eyes.csv", index=False)
    save(pyplot, fig, out / "nearest_neighbor_dr0_dr1.png")


def plot(out):
    _, cfg, _, fit, dev, _, cache, _ = open_study()
    distances = pd.read_csv(out / "summary/grade_distances.csv")
    grades = pd.read_csv(out / "summary/per_grade.csv").query("head == 'probe'")
    destination = out / "figures"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".pending_", dir=out) as temp, TemporaryDirectory(prefix=".mpl_", dir=out) as mpl:
        staging = Path(temp)
        pyplot = plotting(mpl)
        for model in MODELS:
            table = distances.loc[distances.model.eq(model)]
            names = tuple(table.representation.unique())
            _pca(pyplot, out, staging, model, names, dev.level.to_numpy())
            _matrix(pyplot, staging, model, names, table, confusion=False)
            _matrix(pyplot, staging, model, names, grades.loc[grades.model.eq(model)], confusion=True)
            _spectra(pyplot, out, staging, model, names)
        _trajectories(pyplot, out, staging)
        _per_grade(pyplot, out, staging)
        _neighbors(pyplot, out, staging, fit, dev, cache, cfg["seed"])
        staging.rename(destination)
    print(f"Frozen figures in {destination}", flush=True)


def nonlinear(out):
    _, cfg, _, _, dev, _, _, _ = open_study()
    vendor = out / "umap_vendor"
    if vendor.is_dir():
        sys.path.append(str(vendor))
    from umap import UMAP

    seed = cfg["seed"]
    labels = dev.level.to_numpy()
    rng = np.random.default_rng(seed)
    sample = np.sort(np.r_[rng.choice(np.flatnonzero(labels == 0), 300, replace=False), np.flatnonzero(labels > 0)])
    destination = out / "nonlinear"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".pending_", dir=out) as temp, TemporaryDirectory(prefix=".mpl_", dir=out) as mpl:
        staging = Path(temp)
        pyplot = plotting(mpl)
        figures = {"umap": _panels(pyplot, 4, "UMAP fitted on inner training · Fixed development sample", columns=2),
                   "tsne": _panels(pyplot, 4, "Descriptive t-SNE · Fixed development sample", columns=2)}
        for index, (model, name) in enumerate(NONLINEAR_CASES):
            train_z, dev_z = normalized_descriptors(load_blocks(out, model, "fit"), load_blocks(out, model, "dev"), name, seed)
            pca = train_pca(train_z, 50, seed)
            train_x, dev_x = pca.transform(train_z), pca.transform(dev_z)
            reducer = UMAP(n_neighbors=15, min_dist=.1, metric="cosine", n_epochs=300, n_jobs=1,
                           random_state=seed, transform_seed=seed).fit(train_x)
            umap_xy = reducer.transform(dev_x)
            tsne_xy = TSNE(perplexity=30, init="pca", learning_rate="auto", max_iter=1000,
                           random_state=seed, n_jobs=2).fit_transform(dev_x[sample])
            for method, xy in (("umap", umap_xy[sample]), ("tsne", tsne_xy)):
                ax = figures[method][1][index]
                _scatter(ax, xy, labels[sample])
                ax.set(title=f"{model} · {name}", xticks=[], yticks=[])
            np.savez(staging / f"{model}_{name}.npz", umap_development=umap_xy, tsne_sample=tsne_xy, sample_rows=sample)
            print(f"UMAP and t-SNE completed for {model} {name}", flush=True)
        dev.iloc[sample].to_csv(staging / "display_eyes.csv", index=False)
        for method, (fig, axes) in figures.items():
            _legend(fig, axes[0])
            save(pyplot, fig, staging / f"{method}.png")
        write_json(staging / "complete.json", {"cases": NONLINEAR_CASES, "seed": seed,
                                               "display_eyes": len(sample), "training_pca_dimensions": 50,
                                               "umap_fit_eyes": len(train_x), "umap_transformed_eyes": len(dev_x)})
        staging.rename(destination)


def centering_figure(out):
    destination = out / "centering_trajectories.png"
    if destination.exists():
        raise FileExistsError(destination)
    unit = pd.read_csv(out / "summary/metrics.csv").assign(normalization="L2")
    centered = pd.read_csv(out / "centered_probe/metrics.csv").assign(normalization="Training mean + L2")
    table = pd.concat((unit, centered)).query("head == 'probe' and endpoint == 'dr0_vs_dr1_to_4' and model != 'A'")
    table = table.loc[table.representation.isin(("pooled768", "projection256"))].copy()
    table["arm"] = table.model.str[0]
    table["update"] = table.model.str[1:].astype(int)
    with TemporaryDirectory(prefix=".mpl_", dir=out) as temp:
        pyplot = plotting(temp)
        fig, axes = _panels(pyplot, 2, "Development macro F1 under the two normalization protocols", columns=2)
        for ax, (arm, arm_rows) in zip(axes, table.groupby("arm"), strict=True):
            for (name, normalization), case in arm_rows.groupby(["representation", "normalization"], sort=False):
                ax.plot(case["update"], case.macro_f1, "o-" if normalization == "L2" else "o--",
                        color="#137b71" if name == "pooled768" else "#9c4a31", label=f"{name} · {normalization}")
            ax.set(title="SupCon C" if arm == "C" else "Cross-entropy D", xlabel="Optimizer update",
                   ylabel="Macro F1", ylim=(.24, .425))
            ax.grid(alpha=.2)
        _legend(fig, axes[0])
        save(pyplot, fig, destination)
