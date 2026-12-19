"""Draw confusion matrices and inspect a coin beside its I-JEPA anomaly map."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from coin_data.cache import DEFAULT_CACHE
from coin_data.dataset import read_csv


def _matrix(ax, counts, *, labels=("Good", "Defective"), maximum=None, percentages=False):
    """Draw counts on the same axes for all detectors."""
    counts = np.asarray(counts)
    maximum = maximum or counts.max()
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=maximum)
    rows = [f"{name}\n({total} images)" for name, total in zip(labels, counts.sum(axis=1))]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=rows if percentages else labels)
    ax.set(xlabel="Predicted class", ylabel="Actual class")
    ax.tick_params(length=0, pad=7)
    for (i, j), count in np.ndenumerate(counts):
        total = counts[i].sum()
        share = f"\n({count / total:.1%})" if percentages and total else ""
        ax.text(j, i, f"{count}{share}", ha="center", va="center",
                fontsize=16 if percentages else 13, weight="bold",
                color="white" if count > 0.55 * maximum else "#122D41")


def save_confusion_matrix(result, path, *, settings=None, note=None):
    """Draw pooled counts and percentages within each actual class."""
    if settings is None:
        settings = f"k = {result['k']}"
        if "m" in result:
            settings += f", m = {result['m']}"
    if note is None:
        note = "Each fold uses a threshold calibrated on the other four folds."
    fig = Figure(figsize=(7.5, 6), layout="constrained")
    ax = fig.subplots()
    _matrix(ax, result["confusion_matrix"], labels=result["class_order"], percentages=True)
    fig.suptitle(f"{result['method']} · Confusion matrix", weight="bold", fontsize=15)
    ax.set_title(f"Five-fold validation · {result['n']} images · {settings}\n"
                 f"Defect F1 {result['f1']:.2%}", fontsize=12, pad=12)
    fig.supxlabel(note, fontsize=10, color="#3B566A")
    fig.savefig(path, dpi=175)


def save_probe_matrix(result, path):
    """Show the fixed I-JEPA probe with its own training details."""
    save_confusion_matrix(
        result, path,
        settings=f"{result['epochs']} epochs" if "epochs" in result else "Linear probe",
        note="Each fold trains its own linear head. A positive logit predicts a defect.",
    )


def save_probe_grid(matrices, settings, output_path, *, layer):
    """Compare the four I-JEPA classifiers on a common color scale."""

    figure = Figure(figsize=(9, 8), layout="constrained")
    axes = figure.subplots(2, 2)
    panels = [
        (f"layer{layer}", f"Layer {layer} · Linear"),
        ("last4", "Last four layers · Linear"),
        (f"layer{layer}_bn", f"Layer {layer} · BatchNorm + Linear"),
        ("last4_bn", "Last four layers · BatchNorm + Linear"),
    ]
    largest_count = max(counts.max() for counts in matrices.values())
    for ax, (name, title) in zip(axes.flat, panels):
        counts = matrices[name]
        accuracy = counts.trace() / counts.sum()
        _matrix(ax, counts, maximum=largest_count)
        learning_rate, epochs = settings[name]
        ax.set_title(f"{title}\nLearning rate {learning_rate}, {epochs} epochs\n"
                     f"Validation accuracy {accuracy:.1%} ({counts.trace()}/{counts.sum()})")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)


def save_patchcore_matrix(result, path):
    """Show PatchCore's single validation split with AUROC and F1."""
    fig = Figure(figsize=(5, 4), layout="constrained")
    ax = fig.subplots()
    _matrix(ax, result["confusion_matrix"])
    ax.set_title(f'{result["method"]} · masked RGB\nAUROC {result["auroc"]:.3f} | F1 {result["f1"]:.3f}')
    fig.savefig(path, dpi=180)


def save_anomaly_map(run_dir, cache_dir, index, output):
    """Display one aligned coin, its patch scores and the patches used for the decision."""
    info = json.loads((run_dir / "features.json").read_text())
    rows = read_csv(run_dir / "predictions.csv")
    if not 0 <= index < len(rows):
        raise ValueError(f"Choose a development index from 0 to {len(rows) - 1}")
    row = rows[index]
    cache = cache_dir / "inputs" / info["input_cache"]
    absolute = info["n_reference"] + index
    meta = json.loads((cache / "index.json").read_text())[absolute]
    if row["image_id"] != meta["image_id"]:
        raise ValueError("Prepared images and predictions disagree")
    image = np.load(cache / "images.npy", mmap_mode="r")[absolute]
    with np.load(run_dir / "patch_matches.npz") as matches:
        heat = matches["patch_scores"][index]
        top = matches["top_patch_indices"][index]
    if (" ".join(map(str, top)) != row["top_patch_indices"] or
            not np.isclose(heat.flat[top].mean(), float(row["anomaly_score"]), atol=1e-12, rtol=0)):
        raise ValueError("Patch map and recorded score disagree")

    fig = Figure(figsize=(9.4, 5.9), layout="constrained")
    left, right = fig.subplots(1, 2)
    labels = ("good", "defective")
    actual, prediction = (labels[int(row[k])] for k in ("actual", "predicted"))
    fig.suptitle(f"Coin {index} · Fold {row['fold']}", fontsize=16, weight="bold")
    left.set_title(f"Actual {actual} · Predicted {prediction}")
    right.set_title(f"Score {float(row['anomaly_score']):.4f} · Held-out cutoff {float(row['threshold']):.4f}")
    left.imshow(image)
    cmap = colormaps["magma"].with_extremes(bad="#D8E2E4")
    im = right.imshow(heat, cmap=cmap, interpolation="nearest")
    for axis in left, right:
        axis.set_axis_off()
    for cell in top:
        y, x = np.unravel_index(cell, heat.shape)
        right.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, ec="cyan", lw=1.6, fill=False))
    fig.colorbar(im, ax=[left, right], orientation="horizontal", shrink=0.6, pad=0.04,
                 label="Mean cosine distance to good patches")
    fig.supxlabel(f"The {len(top)} outlined cells determine the score. Gray cells were excluded from matching.",
                  fontsize=10, color="#3B566A")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=save_anomaly_map.__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/ijepa_patch_knn/local"))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--index", type=int, default=0, help="Zero-based row of predictions.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run_dir / f"map_{args.index}.png"
    save_anomaly_map(args.run_dir, args.cache_dir, args.index, output)
