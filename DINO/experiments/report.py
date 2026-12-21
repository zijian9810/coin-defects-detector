"""Small tables and figures used by the DINO notebook."""
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from coin_data.dataset import load_dataset, read_csv, write_csv
from evaluation.evaluation import save_anomaly_map


NAMES = {
    "final": "Block 12",
    "final_bn": "Block 12 + BN",
    "last4": "Blocks 9–12",
    "last4_bn": "Blocks 9–12 + BN",
    "patch_knn": "Patch kNN",
}


def split_table(root):
    """Count only the normal reference bank and the five development folds."""
    reference, development = load_dataset(root)
    table = pd.DataFrame(development)
    counts = pd.crosstab(table.fold, table.actual).rename(columns={0: "Good", 1: "Defective"})
    counts["Total"] = counts.sum(axis=1)
    if len(reference) != 4243 or counts.Total.tolist() != [176] * 5:
        raise ValueError("Expected 4,243 references and five folds of 176 coins")
    counts.loc["Total"] = counts.sum()
    counts.columns.name = None
    print(f"Reference bank: {len(reference):,} good coins")
    return counts


def run_folders(cache):
    base = cache / "dino_linear_probe" / "comparison_40"
    return dict(final=base / "layer12", final_bn=base / "layer12_bn",
                last4=base / "last4", last4_bn=base / "last4_bn",
                patch_knn=cache / "dino_patch_knn")


def metric_table(cache, *, patches=False):
    """Report pooled metrics from one held-out prediction per coin."""
    table = {}
    for key, folder in run_folders(cache).items():
        if (key == "patch_knn") != patches:
            continue
        report = json.loads((folder / "results.json").read_text())
        table[NAMES[key]] = {
            title: f"{report[field]:.2%}" for title, field in [
                ("AUROC", "auroc"), ("F1", "f1"), ("Recall", "recall"),
                ("False positive rate", "false_positive_rate")]
        }
        table[NAMES[key]].update({k.upper(): report[k] for k in ("tn", "fp", "fn", "tp")})
    return pd.DataFrame.from_dict(table, orient="index")


def save_fold_metrics(cache, output):
    """Keep audit counts and cutoffs, without private file paths or per-image data."""
    rows = []
    for key, folder in run_folders(cache).items():
        for row in read_csv(folder / "fold_metrics.csv"):
            rows.append(dict(experiment=key, **row))
    write_csv(output, rows)


def defect_table(cache):
    """Show counts for the last-four BN head and patch detector by defect class."""
    table = {}
    for key in ("last4_bn", "patch_knn"):
        rows = read_csv(run_folders(cache)[key] / "breakdowns.csv")
        table[NAMES[key]] = {
            r["category"]: f"{r['tp']} / {r['n']}" for r in rows
            if r["group"] == "category" and r["category"] != "good"
        }
    return pd.DataFrame(table)


def comparison_table(rows):
    """Show the paired scores and absolute differences in percentage points."""
    table = {}
    for row in rows:
        values = {}
        for key in ("auroc", "f1"):
            label = key.upper()
            values[f"DINO {label}"] = f"{row['dino_' + key]:.2%}"
            values[f"I-JEPA {label}"] = f"{row['ijepa_' + key]:.2%}"
            values[f"Δ {label} (pp)"] = f"{row['delta_' + key + '_pp']:+.2f}"
        table[NAMES[row["experiment"]]] = values
    return pd.DataFrame.from_dict(table, orient="index")


def heatmap(cache, index):
    """Render the selected development coin using its recorded top-three patches."""
    folder = run_folders(cache)["patch_knn"]
    output = folder / f"map_{index}.png"
    save_anomaly_map(folder, cache, index, output)
    return output


def comparison_figure(rows, path):
    """Plot paired metrics on identical axes and label DINO minus I-JEPA in points."""
    fig = Figure(figsize=(11.5, 4.45), layout="constrained", facecolor="white")
    axes = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(rows))
    for ax, metric in zip(axes, ("auroc", "f1"), strict=True):
        left = [r["ijepa_" + metric] * 100 for r in rows]
        right = [r["dino_" + metric] * 100 for r in rows]
        ax.hlines(y, left, right, color="#98a9b7", linewidth=2)
        ax.scatter(left, y, color="#196999", s=70, label="I-JEPA", zorder=3)
        ax.scatter(right, y, color="#bd4f1a", marker="D", s=46, label="DINO", zorder=3)
        for i, row in enumerate(rows):
            delta = row["delta_" + metric + "_pp"]
            ax.text(1.02, i, f"{delta:+.2f}", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=10)
        ax.set_xlim(60, 100)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(y, [NAMES[r["experiment"]] for r in rows])
        ax.set_xticks([60, 70, 80, 90, 100], ["60%", "70%", "80%", "90%", "100%"])
        ax.set_title(metric.upper(), loc="left", weight="bold", color="#163750")
        ax.tick_params(length=0, pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e4ebf0")
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    axes[1].text(0.5, -0.20, "Differences in percentage points (DINO − I-JEPA)",
                 ha="center", transform=axes[1].transAxes, color="#415567", fontsize=10)
    fig.savefig(path, dpi=150)
    return path
