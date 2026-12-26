"""Evaluate coin predictions, plot confusion matrices and save reports."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from coin_data.cache import DEFAULT_CACHE
from coin_data.dataset import FAMILIES, MANIFEST, development_rows, image_id, read_csv, write_csv
from coin_data.preprocess import FACES

from .calibration import cross_fit, fit_threshold, fit_validation_threshold


def evaluate(rows, output_dir, *, method, protocol="cross_fit", k=None, m=None, threshold=None,
             metadata=None, manifest=MANIFEST):
    """Apply a decision rule and save predictions, metrics and a confusion matrix."""
    # Check the published split only when scoring CoinDefect6k paths.
    if protocol == "cross_fit" and any(
        folder in str(row.get("image_id", "")) for row in rows for folder in FAMILIES
    ):
        rows = _match_manifest(rows, manifest)
    if protocol != "validation" and threshold is not None:
        raise ValueError("A supplied threshold requires protocol='validation'")
    actual = np.array([row["actual"] for row in rows])
    score_column = "logit" if protocol == "logit" else "anomaly_score"
    scores = np.array([row[score_column] for row in rows], dtype=float)
    if not rows or not np.isfinite(scores).all() or not np.isin(actual, [0, 1]).all():
        raise ValueError("Expected a binary label and a finite score for each coin")

    folds = None
    if protocol != "validation":
        folds = np.array([row["fold"] for row in rows])
        if set(folds) != set(range(5)):
            raise ValueError("Expected folds 0 through 4")

    result = dict(metadata or {})
    result.update(method=method, cross_validation=folds is not None, final_test_evaluated=False)
    cutoffs = None
    if protocol == "cross_fit":
        predicted, cutoffs = cross_fit(actual, scores, folds)
        result.update(decision_rule="anomaly_score >= threshold",
                      threshold_selection="maximize defective-class F1 on four folds, higher cutoff wins ties",
                      final_threshold=fit_threshold(actual, scores),
                      final_threshold_scope=f"all {len(rows)} development images for future use")
        if k is not None:
            result["k"] = k
        if m is not None:
            result["m"] = m

    elif protocol == "logit":
        predicted = probe_predictions(scores)
        result.update(decision_rule="logit > 0", threshold=0.0, threshold_selection="fixed_zero")

    elif protocol == "validation":
        cutoff = fit_validation_threshold(actual, scores) if threshold is None else threshold
        if not np.isfinite(cutoff):
            raise ValueError("Expected a finite cutoff")
        predicted = (scores >= cutoff).astype(int)
        result.update(threshold=float(cutoff), decision_rule="anomaly_score >= threshold",
                      threshold_selection="best_f1_on_validation" if threshold is None else "user_supplied",
                      validation_count=len(rows), validation_good=int((actual == 0).sum()),
                      validation_defective=int(actual.sum()))
    else:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")

    result.update(metrics(actual, predicted, scores))
    result.update(class_order=["good", "defective"],
                  matrix_rows="actual", matrix_columns="predicted", metrics_scope="validation set")
    if folds is not None:
        result.update(_fold_summary(actual, predicted, scores, folds, cutoffs))

    decisions = []
    for i, row in enumerate(rows):
        decision = row.copy()
        if cutoffs is not None:
            decision["threshold"] = float(cutoffs[i])
        decision["predicted"] = int(predicted[i])
        decisions.append(decision)
    groups = list(breakdowns(decisions))
    if protocol == "logit":
        _add_probe_counts(result, groups)
    _write_report(Path(output_dir), result, decisions, groups)
    if protocol == "cross_fit":
        write_csv(Path(output_dir) / "scores.csv", rows)
    return result


def _write_report(output, result, decisions, groups):
    """Write the shared report and any available group breakdowns."""
    output.mkdir(parents=True, exist_ok=True)
    if result["cross_validation"]:
        write_csv(output / "fold_metrics.csv", result["folds"])
    write_csv(output / "predictions.csv", decisions)
    if groups:
        write_csv(output / "breakdowns.csv", groups)
    save_confusion_matrix(result, output / "confusion_matrix.png")
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def confusion_counts(actual, predicted):
    """Keep good and defective in the same order, even for a single-class subset."""
    return confusion_matrix(actual, predicted, labels=[0, 1])


def probe_predictions(logits):
    """The fixed probe and its optional grid search both use a strict zero cutoff."""
    return (np.asarray(logits) > 0).astype(int)


def metrics(actual, predicted, scores):
    """Compute binary metrics for one fold or a complete set of predictions."""
    counts = confusion_counts(actual, predicted)
    tn, fp, fn, tp = counts.ravel().tolist()
    good = tn + fp
    defects = tp + fn
    return dict(
        n=len(actual),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),
        recall=tp / defects if defects else None,
        false_positive_rate=fp / good if good else None,
        accuracy=(tp + tn) / len(actual),
        tn=tn, fp=fp, fn=fn, tp=tp, confusion_matrix=counts.tolist(),
        auroc=float(roc_auc_score(actual, scores)) if good and defects else None,
        average_precision=float(average_precision_score(actual, scores)) if defects else None,
    )


def _draw_matrix(ax, counts, *, labels=("Good", "Defective"), maximum=None, percentages=False):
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
    """Plot a metrics() or evaluate() report with percentages by actual class."""
    title = "Confusion matrix"
    if result.get("method"):
        title = f"{result['method']} · {title}"
    summary = [f"{result['n']} images", f"Defect F1 {result['f1']:.2%}"]
    if result.get("auroc") is not None:
        summary.append(f"AUROC {result['auroc']:.2%}")
    if settings:
        summary.append(settings)

    fig = Figure(figsize=(7.5, 6), layout="constrained")
    ax = fig.subplots()
    labels = result.get("class_order", ("Good", "Defective"))
    _draw_matrix(ax, result["confusion_matrix"], labels=labels, percentages=True)
    fig.suptitle(title, weight="bold", fontsize=15)
    ax.set_title(" · ".join(summary), fontsize=12, pad=12)
    if note:
        fig.supxlabel(note, fontsize=10, color="#3B566A")
    fig.savefig(path, dpi=175)


def breakdowns(rows):
    """Summarize errors after prediction. Leave undefined rates blank."""
    groups = defaultdict(list)
    for row in rows:
        category = row.get("category")
        if category:
            groups[("category", category, "", "")].append(row)
        match = re.search(r"(CAM\d+)-(\d{4})(\d{2})(\d{2})", str(row.get("image_id", "")))
        if not match:
            continue
        camera, year, month, day = match.groups()
        date = f"{year}-{month}-{day}"
        groups[("date", "", date, "")].append(row)
        groups[("date_camera", "", date, camera)].append(row)
        # DIRTY is the only defect represented on two different dates.
        if category == "DIRTY":
            groups[("dirty_date", category, date, "")].append(row)
            groups[("dirty_date_camera", category, date, camera)].append(row)

    for (group, category, date, camera), subset in sorted(groups.items()):
        tn, fp, fn, tp = confusion_counts(
            [r["actual"] for r in subset], [r["predicted"] for r in subset]
        ).ravel().tolist()
        yield dict(
            group=group, category=category, date=date, camera=camera, n=len(subset),
            tn=tn, fp=fp, fn=fn, tp=tp,
            recall=tp / (tp + fn) if tp + fn else "",
            false_positive_rate=fp / (fp + tn) if fp + tn else "",
        )


def _fold_summary(actual, predicted, scores, folds, cutoffs):
    """Summarize held-out predictions for each fold."""
    details = []
    for fold in range(5):
        held = folds == fold
        stats = metrics(actual[held], predicted[held], scores[held])
        del stats["confusion_matrix"]  # The fold CSV already has tn, fp, fn and tp.
        stats["held_out_fold"] = fold
        stats["threshold"] = float(cutoffs[held][0]) if cutoffs is not None else 0.0
        stats["calibration_n"] = int((~held).sum()) if cutoffs is not None else 0
        details.append(stats)

    f1 = [row["f1"] for row in details]
    return dict(folds=details, mean_fold_f1=float(np.mean(f1)), sd_fold_f1=float(np.std(f1, ddof=1)),
                metrics_scope="pooled held-out development predictions")


def _add_probe_counts(result, groups):
    """Keep the fold and category counts in the original probe report."""
    result["total"] = result["n"]
    result["errors"] = result["fp"] + result["fn"]
    result["matrix_axes"] = "rows=actual, columns=predicted"
    result["per_fold"] = {
        str(row["held_out_fold"]): [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
        for row in result["folds"]
    }
    result["per_category"] = {}
    for row in groups:
        if row["group"] == "category":
            result["per_category"][row["category"]] = dict(total=row["n"], misclassified=row["fp"] + row["fn"])


def _match_manifest(rows, manifest=MANIFEST):
    """Check every label and fold against the complete active manifest."""
    remaining = {row["image_id"]: row for row in development_rows(manifest)}
    matched = []
    for row in rows:
        name = image_id(row["image_id"])
        coin = remaining.pop(name, None)
        if coin is None:
            raise ValueError(f"Duplicate or unknown image: {name}")
        for field in ("actual", "fold", "category"):
            if str(row[field]) != str(coin[field]):
                raise ValueError(f"Incorrect {field} for {name}")
        record = row.copy()
        record.update(coin)
        record["anomaly_score"] = float(row["anomaly_score"])
        matched.append(record)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} development scores")
    return matched


def score_rows(development, index, scores, matches=None):
    """Attach labels only after the detectors have produced all scores."""
    rows = []
    for row, metadata, score in zip(development, index, scores, strict=True):
        if metadata["image_id"] != row["image_id"]:
            raise ValueError("Development IDs differ from the feature order")
        rows.append(dict(row, anomaly_score=float(score), face=metadata["face"],
                         rotation_ccw_degrees=metadata["rotation_ccw_degrees"]))
    if matches is not None:
        with np.load(matches) as data:
            for row, heat, top in zip(rows, data["patch_scores"], data["top_patch_indices"], strict=True):
                row.update(scored_patches=int(np.isfinite(heat).sum()),
                           top_patch_indices=" ".join(map(str, top)))
    return rows


def report_knn(development, prepared, scores, info, output, *, method, k, m=None):
    """Save the feature index and report development scores for either kNN experiment."""
    n = len(prepared.index) - len(development)
    matches = output / "patch_matches.npz" if m is not None else None
    rows = score_rows(development, prepared.index[n:], scores, matches)
    write_csv(output / "image_index.csv", [
        dict(index=i, split="reference" if i < n else "development", **row)
        for i, row in enumerate(prepared.index)
    ])
    info.update(input_cache=prepared.directory.name, n_reference=n)
    (output / "features.json").write_text(json.dumps(info, indent=2) + "\n")
    results = evaluate(rows, output, method=method, protocol="cross_fit", k=k, m=m)
    print(f"Pooled F1 {results['f1']:.4%}, matrix {results['confusion_matrix']}. See {output}")
    return results


def _read_predictions(folder):
    """Index saved kNN decisions by image ID so the file order doesn't matter."""
    report = json.loads((folder / "results.json").read_text())
    if "k" not in report:
        raise ValueError("Paired kNN comparison requires the neighbor count. Pass --k during replay.")
    thresholds = {row["held_out_fold"]: row["threshold"] for row in report["folds"]}
    rows = _match_manifest(read_csv(folder / "predictions.csv"))
    for row in rows:
        cutoff = thresholds[row["fold"]]
        row["predicted"] = int(row["predicted"])
        if float(row["threshold"]) != cutoff or row["predicted"] != int(row["anomaly_score"] >= cutoff):
            raise ValueError(f"Incorrect held-out prediction for {row['image_id']}")
    return {row["image_id"]: row for row in rows}, report["k"]


def compare(ijepa, resnet18, output):
    """Write paired counts in manifest order, independent of prediction row order."""
    left, k_left = _read_predictions(Path(ijepa))
    right, k_right = _read_predictions(Path(resnet18))
    if k_left != k_right:
        raise ValueError("Runs use different neighbor counts")

    groups = defaultdict(list)
    for row in development_rows():
        key = row["image_id"]
        a, b = left[key], right[key]
        if (a["face"] != b["face"] or a["face"] not in FACES
                or float(a["rotation_ccw_degrees"]) != float(b["rotation_ccw_degrees"])):
            raise ValueError(f"Different input alignment for {key}")
        pair = (a["actual"] == a["predicted"], b["actual"] == b["predicted"])
        groups["all_images"].append(pair)
        groups["all_defects" if a["actual"] else "all_good"].append(pair)
        if a["actual"]:
            groups[a["category"]].append(pair)
    rows = []
    for name, pairs in groups.items():
        both = pairs.count((True, True))
        ijepa_only = pairs.count((True, False))
        resnet_only = pairs.count((False, True))
        rows.append(dict(
            group=name, n=len(pairs), both_correct=both, both_wrong=pairs.count((False, False)),
            ijepa_only_correct=ijepa_only, resnet_only_correct=resnet_only,
            ijepa_correct=both + ijepa_only, resnet_correct=both + resnet_only,
        ))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    return rows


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
        _draw_matrix(ax, counts, maximum=largest_count)
        learning_rate, epochs = settings[name]
        ax.set_title(f"{title}\nLearning rate {learning_rate}, {epochs} epochs\n"
                     f"Validation accuracy {accuracy:.1%} ({counts.trace()}/{counts.sum()})")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="Recompute a five-fold report from saved scores")
    replay.add_argument("--scores", required=True, type=Path)
    replay.add_argument("--output-dir", required=True, type=Path)
    replay.add_argument("--method", required=True, help="Detector name for the figure and report")
    replay.add_argument("--k", type=int, help="Number of neighbors used for scoring, if applicable")
    replay.add_argument("--m", type=int, help="Number of top patches, omit for whole-coin scores")

    pair = commands.add_parser("compare", help="Compare I-JEPA and ResNet-18 predictions by coin")
    pair.add_argument("--ijepa", type=Path, default=DEFAULT_CACHE / "ijepa_patch_knn")
    pair.add_argument("--resnet18", type=Path, default=DEFAULT_CACHE / "resnet18_global_knn")
    pair.add_argument("--output", type=Path, default=DEFAULT_CACHE / "paired_comparison.csv")

    heatmap = commands.add_parser("heatmap", help=save_anomaly_map.__doc__)
    heatmap.add_argument("--run-dir", type=Path, default=DEFAULT_CACHE / "ijepa_patch_knn")
    heatmap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    heatmap.add_argument("--index", type=int, default=0, help="Zero-based row of predictions.csv")
    heatmap.add_argument("--output", type=Path)

    args = parser.parse_args(argv)
    if args.command == "compare":
        rows = compare(args.ijepa, args.resnet18, args.output)
        print(f"Paired {rows[0]['n']} held-out decisions in {args.output}")
    elif args.command == "heatmap":
        output = args.output or args.run_dir / f"map_{args.index}.png"
        save_anomaly_map(args.run_dir, args.cache_dir, args.index, output)
    else:
        rows = read_csv(args.scores)
        for row in rows:
            row["actual"] = int(row["actual"])
            row["fold"] = int(row["fold"])
            row["anomaly_score"] = float(row["anomaly_score"])
        result = evaluate(rows, args.output_dir, method=args.method, k=args.k, m=args.m)
        print(f"{args.method} pooled F1 {result['f1']:.2%}")
        print(f"Confusion matrix (rows actual, good then defective) {result['confusion_matrix']}")


if __name__ == "__main__":
    main()
