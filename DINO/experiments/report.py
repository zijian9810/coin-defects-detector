"""Verify held-out DINO scores and prepare tables for the notebook."""
import json

import numpy as np

from coin_data.dataset import development_rows, load_dataset, read_csv, write_csv
from evaluation.calibration import cross_fit
from evaluation.evaluation import metrics, probe_predictions, save_anomaly_map


NAMES = {
    "final": "Block 12",
    "final_bn": "Block 12 + BN",
    "last4": "Blocks 9–12",
    "last4_bn": "Blocks 9–12 + BN",
    "patch_knn": "Patch kNN",
}


def split_table(root):
    """Count only the normal reference bank and the five development folds."""
    import pandas as pd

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
    import pandas as pd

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


def score_run(folder, expected, *, probe=None):
    """Verify the split and reconstruct held-out decisions from the raw scores."""
    rows = read_csv(folder / "predictions.csv")
    actual_split = {r["image_id"]: (int(r["actual"]), int(r["fold"]), r["category"]) for r in rows}
    if len(rows) != len(expected) or actual_split != expected:
        raise ValueError(f"Image IDs, labels, categories or folds differ in {folder}")
    y = np.array([int(r["actual"]) for r in rows])
    column = "anomaly_score" if probe is None else "logit"
    scores = np.array([float(r[column]) for r in rows])
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite scores in {folder}")
    if probe is None:
        report = json.loads((folder / "results.json").read_text())
        info = json.loads((folder / "features.json").read_text())
        if info["n_reference"] != 4243 or info.get("normalization", "shared") != "shared":
            raise ValueError(f"Expected 4,243 references and shared normalization in {folder}")
        if (report["k"], report["m"]) != (4, 3):
            raise ValueError(f"Expected k=4 and m=3 in {folder}")
        folds = [int(r["fold"]) for r in rows]
        predicted, thresholds = cross_fit(y, scores, folds)
        if not np.array_equal(thresholds, [float(r["threshold"]) for r in rows]):
            raise ValueError(f"Incorrect cross-fitted cutoffs in {folder}")
    else:
        meta = json.loads((folder / "metadata.json").read_text())
        settings = dict(epochs=40, batch_size=32, learning_rate=0.01, seed=42,
                        momentum=0.0, l2_strength=1 / 704, mode=f"fixed_{probe}",
                        preprocessing_version="masked-rgb-v1")
        if any(meta[key] != value for key, value in settings.items()):
            raise ValueError(f"Unexpected training settings in {folder}")
        if meta.get("normalization", "shared") != "shared":
            raise ValueError(f"Expected shared normalization in {folder}")
        predicted = probe_predictions(scores)
    if not np.array_equal(predicted, [int(r["predicted"]) for r in rows]):
        raise ValueError(f"Incorrect held-out predictions in {folder}")
    stats = metrics(y, predicted, scores)
    del stats["confusion_matrix"]  # The four counts are separate CSV columns.
    return stats


def save_metrics(cache, output_dir):
    """Export pooled scores and the five held-out folds for each DINO run."""
    expected = {r["image_id"]: (r["actual"], r["fold"], r["category"]) for r in development_rows()}
    pooled, folds = [], []
    for name, folder in run_folders(cache).items():
        probe = None if name == "patch_knn" else folder.name
        stats = score_run(folder, expected, probe=probe)
        pooled.append(dict(experiment=name, **stats))
        for row in read_csv(folder / "fold_metrics.csv"):
            folds.append(dict(experiment=name, **row))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "pooled_metrics.csv", pooled, lineterminator="\n")
    write_csv(output_dir / "fold_metrics.csv", folds, lineterminator="\n")


def defect_table(cache):
    """Show counts for the last-four BN head and patch detector by defect class."""
    import pandas as pd

    table = {}
    for key in ("last4_bn", "patch_knn"):
        rows = read_csv(run_folders(cache)[key] / "breakdowns.csv")
        table[NAMES[key]] = {
            r["category"]: f"{r['tp']} / {r['n']}" for r in rows
            if r["group"] == "category" and r["category"] != "good"
        }
    return pd.DataFrame(table)


def heatmap(cache, index):
    """Render the selected development coin using its recorded top-three patches."""
    folder = run_folders(cache)["patch_knn"]
    output = folder / f"map_{index}.png"
    save_anomaly_map(folder, cache, index, output)
    return output
