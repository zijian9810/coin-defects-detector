"""Three-region calibration plots and paired development-set scores."""
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from coin_data.illumination import luminance
from coin_data.preprocess import estimate_geometry
from experiments import background_bias as bias

REGIONS = {"background": "Background", "full": "Full image", "coin": "Coin only"}
FEATURES = {"A1": "Brightness", "A2": "Contrast", "A3": "Color", "A4": "Spatial"}
CORRECTIONS = {"background": "Background mean", "background_std": "Background SD",
               "background_color": "RGB fractions", "quadratic": "Quadratic surface"}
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
    """Show the complete exterior, original frame and coin with the same rim."""
    coin = estimate_geometry(image).coin_mask
    fig = Figure(figsize=(9.5, 3.2), layout="constrained")
    axes = fig.subplots(1, 3)
    axes[0].imshow(np.where(coin, 0, luminance(image)), cmap="gray", vmin=0, vmax=12)
    axes[1].imshow(image)
    axes[2].imshow(np.where(coin[..., None], image, 0))
    for ax, region in zip(axes, bias.REGIONS, strict=True):
        ax.set_title(REGIONS[region], fontsize=11)
        ax.set_axis_off()
    return fig


def _chart(rows, cols, height, title, *, sharex=False, sharey=False, width=10):
    fig = Figure(figsize=(width, height), layout="constrained")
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
    fig, axes = _chart(3, 2, 7.2, "Original brightness distributions", sharex="row", sharey="row")
    for i, region in enumerate(bias.REGIONS):
        field = region + "_mean"
        bins = np.histogram_bin_edges(original[field], bins=30)
        for ax, source in zip(axes[i], bias.SOURCES):
            subset = original[original.source == source]
            _histogram(ax, subset[field].to_numpy(), subset.label.to_numpy(), bins)
            if i == 0:
                ax.set_title(source.title(), fontsize=11)
            ax.set_xlabel(f"{REGIONS[region]} · mean luminance")
        axes[i, 0].set_ylabel("Within class (%)")
    return fig


def scatter(original):
    """Compare original exterior and coin luminance on shared axes."""
    fig, axes = _chart(1, 2, 3.7, "Original photographs", sharex=True, sharey=True)
    for ax, source in zip(axes.flat, bias.SOURCES):
        group = original[original.source == source]
        for label, color in enumerate(COLORS):
            subset = group[group.label == label]
            ax.scatter(subset.background_mean, subset.coin_mean, s=11, c=color, alpha=.55, linewidths=0)
        ax.set_title(source.title(), fontsize=11)
    fig.supxlabel("Mean background luminance", fontsize=10)
    fig.supylabel("Mean luminance inside the coin rim", fontsize=10)
    return fig


def _held_out(rows, folder, source, key, region):
    """Collect each photograph once under its own validation fold's calibration."""
    subset = [row for row in rows if row["source"] == source]
    labels = np.array([row["label"] for row in subset])
    splits = []
    for held, before, after in bias.paired_folds(subset, folder, key, region):
        splits.append((labels[held], before[held], after[held]))
    return tuple(np.concatenate(parts) for parts in zip(*splits))


def _histogram(ax, values, labels, edges):
    for label, color in enumerate(COLORS):
        group = values[labels == label]
        weights = np.full(len(group), 100 / len(group))
        ax.hist(group, bins=edges, weights=weights, color=color, alpha=.60)


def comparison(rows, folder, key):
    """Compare the same held-out photographs across all three measurement regions."""
    fig, axes = _chart(3, 4, 7.2, FEATURES[key] + " · before and after", width=12)
    xlabel = {"A1": "Mean luminance", "A2": "Mean within-quadrant SD", "A3": "Red fraction"}
    for i, region in enumerate(bias.REGIONS):
        for j, source in enumerate(bias.SOURCES):
            labels, before, after = _held_out(rows, folder, source, key, region)
            left, right = axes[i, 2 * j:2 * j + 2]
            right.sharex(left)
            right.sharey(left)
            right.tick_params(labelleft=False)
            if key != "A3":
                edges = np.histogram_bin_edges(np.r_[before, after], bins=26)
            for ax, values, stage in zip((left, right), (before, after), ("Before", "After")):
                if key == "A3":
                    for label, color in enumerate(COLORS):
                        red, green = values[labels == label].T
                        ax.scatter(red, green, s=9, color=color, alpha=.55, linewidths=0)
                else:
                    _histogram(ax, values[:, 0], labels, edges)
                if i == 0:
                    ax.set_title(f"{source.title()} · {stage}", fontsize=10)
                ax.locator_params(axis="x", nbins=4)
        unit = "Green fraction" if key == "A3" else "Within class (%)"
        axes[i, 0].set_ylabel(REGIONS[region] + "\n" + unit, fontsize=10)
    fig.supxlabel(xlabel[key], fontsize=10)
    return fig


def spatial(rows, folder, region):
    """Show all three normalized differences in the selected region."""
    fig, axes = _chart(3, 4, 6.5, "Spatial differences · " + REGIONS[region], width=12)
    for j, source in enumerate(bias.SOURCES):
        labels, before, after = _held_out(rows, folder, source, "A4", region)
        for i, direction in enumerate(("Left − right", "Top − bottom", "Diagonal")):
            edges = np.histogram_bin_edges(np.r_[before[:, i], after[:, i]], bins=24)
            left, right = axes[i, 2 * j:2 * j + 2]
            right.sharey(left)
            right.tick_params(labelleft=False)
            for ax, values, stage in zip((left, right), (before, after), ("Before", "After")):
                _histogram(ax, values[:, i], labels, edges)
                ax.locator_params(axis="x", nbins=4)
                if i == 0:
                    ax.set_title(f"{source.title()} · {stage}", fontsize=10)
            axes[i, 0].set_ylabel(direction + "\nWithin class (%)", fontsize=9)
    fig.supxlabel("Normalized difference in quadrant luminance", fontsize=10)
    return fig


def brightness_table(measured):
    """Summarize held-out brightness, class gaps and pixel range by source and method."""
    records = []
    for (source, method), group in measured.groupby(["source", "method"], sort=False):
        row = dict(source=source, method=method, n=len(group))
        for region in bias.REGIONS:
            stats = group.groupby("label")[region + "_mean"].agg(["mean", "std"])
            for label, name in enumerate(("good", "defective")):
                row[f"{region}_{name}"] = stats.loc[label, "mean"]
                row[f"{region}_{name}_sd"] = stats.loc[label, "std"]
            row[region + "_gap"] = abs(stats.loc[0, "mean"] - stats.loc[1, "mean"])
        row["pearson_r"] = group.background_mean.corr(group.coin_mean)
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
            for region in bias.REGIONS:
                key = f"{region}_{name.lower()}"
                record[REGIONS[region] + " mean ± SD"] = f"{row[key]:.3f} ± {row[key + '_sd']:.3f}"
            records.append(record)
    return pd.DataFrame(records).set_index(["Source", "Class"])


def classification_table(results):
    """Keep average fold AUROC separate from AUROC over all out-of-fold probabilities."""
    frame = pd.DataFrame(results)
    keys = ["source", "region", "method", "features"]
    means = frame[frame.fold != "pooled"].groupby(keys).auroc.mean()
    return frame.join(means.rename("mean_fold_auroc"), on=keys)


def score_table(scores):
    """Compare equal-weight fold means within region, source and feature."""
    keys = ["source", "region", "features", "method"]
    pooled = scores[scores.fold == "pooled"].set_index(keys)["mean_fold_auroc"]
    index, rows = [], []
    for source in bias.SOURCES:
        for key, method in bias.PAIRS.items():
            index.append((source.title(), key + " " + FEATURES[key], CORRECTIONS[method]))
            values = [pooled.loc[source, region, key, condition]
                      for region in bias.REGIONS for condition in ("original", method)]
            rows.append([f"{100 * value:.2f}%" for value in values])
    index = pd.MultiIndex.from_tuples(index, names=["Source", "Feature", "Correction"])
    headers = [REGIONS[region] for region in bias.REGIONS]
    columns = pd.MultiIndex.from_product([headers, ["Before", "After"]])
    return pd.DataFrame(rows, index=index, columns=columns)
