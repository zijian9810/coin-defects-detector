"""Tables and figures for the development-set illumination and corner probes."""
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image

from coin_data.illumination import luminance
from coin_data.preprocess import CORNER_SIZE, background_mask, coin_mask, extract_corners
from experiments import background_bias as bias
from experiments.utils.background_features import extract_background_features

METHODS = {"original": "Original", "mean": "Mean", "mean_std": "Mean + SD",
           "rgb": "RGB", "histogram": "Histogram", "background": "Background"}
FEATURES = ["Brightness", "Contrast", "Color", "Spatial", "Texture", "All 9", "RGB 24"]
CLASSES = ["Good", "Defective"]
COLORS = ["#2465ad", "#c9413d"]


def counts(rows, by):
    """Show the four source and label combinations together."""
    frame = pd.DataFrame(rows)
    frame["label"] = frame.label.map(dict(enumerate(CLASSES)))
    frame["source"] = frame.source.str.title()
    if by == "date":
        frame[by] = pd.to_datetime(frame[by], format="%Y%m%d").dt.date
    table = pd.crosstab(frame[by], [frame.source, frame.label])
    columns = pd.MultiIndex.from_product([["Circulation", "Production"], CLASSES])
    table = table.reindex(columns=columns)
    table["Total"] = table.sum(axis=1)
    table.loc["Total"] = table.sum()
    return table


def read_measurements(folder, rows):
    """Require one observation per photograph and method, from its own validation fold."""
    data = pd.read_csv(folder / "measurements.csv")
    expected = pd.DataFrame(rows).set_index("image_id")[["source", "label", "fold"]].sort_index()
    for method in bias.METHODS:
        actual = data[data.method == method].set_index("image_id")
        if not actual[expected.columns].sort_index().equals(expected):
            raise ValueError(f"Missing or inconsistent held-out measurements for {method}")
    return data


def regions(image):
    """Show the original RGB image and the three disjoint measurement regions."""
    photo = Image.fromarray(image)
    coin = np.asarray(coin_mask(photo), dtype=bool)
    background = background_mask(photo)
    corners = ~(coin | background)
    if corners.sum() != 4 * CORNER_SIZE ** 2:
        raise ValueError("A measurement corner intersects the coin")
    y = luminance(image)
    fig = Figure(figsize=(10, 2.7), layout="constrained")
    axes = fig.subplots(1, 4)
    axes[0].imshow(image)
    axes[1].imshow(np.where(coin[..., None], image, 0))
    for ax, mask in zip(axes[2:], [background, corners]):
        ax.imshow(np.where(mask, y, 0), cmap="gray", vmin=0, vmax=12)
    for ax, title in zip(axes, ["Original RGB", "Coin", "Reference background", "Four corners"]):
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    return fig


def _chart(rows, cols, height, title, *, sharex=False, sharey=False):
    fig = Figure(figsize=(10, height), layout="constrained")
    axes = fig.subplots(rows, cols, sharex=sharex, sharey=sharey, squeeze=False)
    fig.suptitle(title, x=0.065, ha="left", fontsize=13, weight="bold")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#e4e9ef", linewidth=0.7)
        ax.tick_params(labelsize=9)
    handles = [Line2D([], [], marker="o", color=c, linestyle="none") for c in COLORS]
    fig.legend(handles, CLASSES, ncol=2, frameon=False, loc="upper right", fontsize=10)
    return fig, axes


def distributions(original):
    """Weight observations within each class so bar heights are comparable."""
    fig, axes = _chart(2, 2, 5.6, "Original brightness distributions", sharex="row", sharey="row")
    for i, (field, region) in enumerate([("corner_mean", "Four corners"), ("coin_mean", "Coin")]):
        bins = np.histogram_bin_edges(original[field], bins=30)
        for ax, source in zip(axes[i], bias.SOURCES):
            subset = original[original.source == source]
            for label, color in enumerate(COLORS):
                values = subset.loc[subset.label == label, field]
                ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                        color=color, alpha=0.60)
            if i == 0:
                ax.set_title(source.title(), fontsize=11)
            ax.set_xlabel(f"{region} · mean luminance")
        axes[i, 0].set_ylabel("Within class (%)")
    return fig


def scatter(frame, source=None):
    """Compare sources on original images or all corrections within a single source."""
    if source is None:
        fig, axes = _chart(1, 2, 3.7, "Original photographs", sharex=True, sharey=True)
        panels = [(s.title(), frame[(frame.source == s) & (frame.method == "original")])
                  for s in bias.SOURCES]
    else:
        fig, axes = _chart(2, 3, 5.9, source.title() + " · held-out photographs", sharex=True, sharey=True)
        panels = [(title, frame[(frame.source == source) & (frame.method == method)])
                  for method, title in METHODS.items()]
    for ax, (title, group) in zip(axes.flat, panels, strict=True):
        for label, color in enumerate(COLORS):
            subset = group[group.label == label]
            ax.scatter(subset.corner_mean, subset.coin_mean, s=11, c=color, alpha=.55, linewidths=0)
        ax.set_title(title, fontsize=11)
    fig.supxlabel("Mean luminance of the four corners", fontsize=10)
    fig.supylabel("Mean luminance inside the coin rim", fontsize=10)
    return fig


def paired(frame, method="background"):
    """Pair by image ID. The diagonal denotes unchanged luminance."""
    fig, axes = _chart(2, 2, 6.0, METHODS[method] + " correction · matched images")
    for j, source in enumerate(bias.SOURCES):
        group = frame[frame.source == source].set_index("image_id")
        before = group[group.method == "original"]
        after = group[group.method == method].loc[before.index]
        for i, (field, label) in enumerate([("corner_mean", "Corners"), ("coin_mean", "Coin")]):
            ax = axes[i, j]
            x, y = before[field], after[field]
            limits = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(limits, limits, "--", color="#657487", linewidth=1)
            for k, color in enumerate(COLORS):
                use = before.label == k
                ax.scatter(x[use], y[use], color=color, s=10, alpha=.5, linewidths=0)
            ax.set_title(f"{source.title()} · {label}", fontsize=11)
    fig.supxlabel("Before correction", fontsize=10)
    fig.supylabel("After correction", fontsize=10)
    return fig


def sample_rows(rows, seed=42, per_group=10):
    """Draw the same preview sample for every method. All images enter the metrics."""
    rng = np.random.default_rng(seed)
    groups = []
    for source in bias.SOURCES:
        for label in (0, 1):
            group = [r for r in rows if r["source"] == source and r["label"] == label]
            groups.append(rng.choice(group, size=per_group, replace=False))
    return list(zip(*groups))


def comparison(root, examples, folder, *, corners=False):
    """Display the same four images at fixed intensity limits across all columns."""
    fig = Figure(figsize=(10, 6.3), layout="constrained")
    axes = fig.subplots(len(examples), len(METHODS))
    for i, row in enumerate(examples):
        for j, (method, title) in enumerate(METHODS.items()):
            ax = axes[i, j]
            rgb = bias.corrected_image(root, row, folder, method)
            if corners:
                tl, tr, bl, br = luminance(extract_corners(rgb))
                ax.imshow(np.block([[tl, tr], [bl, br]]), cmap="gray", vmin=0, vmax=12,
                          interpolation="nearest")
            else:
                ax.imshow(np.clip(rgb, 0, 255).round().astype(np.uint8))
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(row["source"].title() + "\n" + CLASSES[row["label"]],
                              rotation=0, ha="right", va="center", labelpad=8, fontsize=10)
    return fig


def brightness_table(measured):
    """Summarize held-out brightness, class gaps and pixel range by source and method."""
    records = []
    for (source, method), group in measured.groupby(["source", "method"], sort=False):
        row = dict(source=source, method=method, n=len(group))
        for region in ("corner", "coin"):
            stats = group.groupby("label")[region + "_mean"].agg(["mean", "std"])
            for label, name in enumerate(("good", "defective")):
                row[f"{region}_{name}"] = stats.loc[label, "mean"]
                row[f"{region}_{name}_sd"] = stats.loc[label, "std"]
            row[region + "_gap"] = abs(stats.loc[0, "mean"] - stats.loc[1, "mean"])
        row["pearson_r"] = group.corner_mean.corr(group.coin_mean)
        for key in ("below_zero", "above_255", "outside"):
            row[key] = group[key].mean()
        records.append(row)
    return pd.DataFrame(records)


def original_table(brightness):
    """Display class means and sample standard deviations on the original 0–255 scale."""
    records = []
    for row in brightness[brightness.method == "original"].to_dict("records"):
        for name in CLASSES:
            record = {"Source": row["source"].title(), "Class": name}
            for region in ("corner", "coin"):
                key = f"{region}_{name.lower()}"
                record[region.title() + " mean ± SD"] = f"{row[key]:.3f} ± {row[key + '_sd']:.3f}"
            records.append(record)
    return pd.DataFrame(records).set_index(["Source", "Class"])


def range_table(brightness):
    table = brightness.set_index(["source", "method"])[["below_zero", "above_255", "outside"]]
    return (100 * table).round(6).rename(columns={
        "below_zero": "Below 0 (%)", "above_255": "Above 255 (%)", "outside": "Either (%)"})


def gap_table(brightness):
    table = brightness.set_index(["source", "method"])[["corner_gap", "coin_gap", "pearson_r"]]
    return table.round(4).rename(columns={
        "corner_gap": "Corner gap", "coin_gap": "Coin gap", "pearson_r": "Pearson r"})


def feature_table(root, row):
    """Show one measured example for each component of the nine-feature vector."""
    features = extract_background_features(extract_corners(bias.read_image(root, row)))
    table = [{"Group": name, "Values": ", ".join(f"{v:.4f}" for v in features[key])}
             for key, name in zip(bias.FEATURES[:5], FEATURES[:5])]
    return pd.DataFrame(table).set_index("Group")


def classification_table(results):
    """Keep average fold AUROC separate from AUROC over all out-of-fold probabilities."""
    frame = pd.DataFrame(results)
    keys = ["source", "method", "features"]
    means = frame[frame.fold != "pooled"].groupby(keys).auroc.mean()
    return frame.join(means.rename("mean_fold_auroc"), on=keys)


def score_table(summary, features="baseline"):
    table = summary[summary.features == features].set_index(["source", "method"])
    columns = {"mean_fold_auroc": "Mean AUROC", "auroc": "Pooled AUROC",
               "recall": "Recall", "false_positive_rate": "FPR", "f1": "F1"}
    return (100 * table[list(columns)]).round(2).rename(columns=columns).add_suffix(" (%)")


def heatmap(summary, source):
    """Show the mean of five within-fold AUROCs on one scale for both sources."""
    table = summary[summary.source == source].pivot(index="method", columns="features",
                                                  values="mean_fold_auroc")
    values = table.loc[list(METHODS), list(bias.FEATURES)].to_numpy()
    fig = Figure(figsize=(10, 4.0), layout="constrained")
    ax = fig.subplots()
    norm = TwoSlopeNorm(vmin=0, vcenter=0.5, vmax=1)
    image = ax.imshow(values, norm=norm, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES)
    ax.set_yticks(range(len(METHODS)), METHODS.values())
    ax.set_title(source.title() + " · five-fold mean AUROC (%)", loc="left", pad=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=10)
    for (i, j), value in np.ndenumerate(values):
        color = "white" if abs(value - 0.5) > 0.28 else "#142438"
        ax.text(j, i, f"{100 * value:.1f}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, ticks=[0, 0.25, 0.5, 0.75, 1], format="{x:.0%}")
    return fig
