"""Turn coin scores into predictions, metrics and figures for the four experiments."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from coin_data.dataset import development_rows, image_id, read_csv, write_csv
from coin_data.preprocess import FACES

from . import visualization
from .calibration import cross_fit, fit_threshold, fit_validation_threshold


def evaluate(rows, output_dir, *, method, protocol="cross_fit", k=4, m=None, threshold=None, metadata=None):
    """Apply the experiment's decision rule, then report the same metrics for every method."""
    if protocol == "cross_fit":
        rows = _match_manifest(rows)
    if protocol != "validation" and threshold is not None:
        raise ValueError("Only PatchCore accepts a supplied threshold")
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
        # kNN: each image uses a cutoff fitted without its own fold.
        predicted, cutoffs = cross_fit(actual, scores, folds)
        result.update(k=k, decision_rule="anomaly_score >= threshold",
                      threshold_selection="maximize defective-class F1 on four folds, higher cutoff wins ties",
                      final_threshold=fit_threshold(actual, scores),
                      final_threshold_scope=f"all {len(rows)} development images for future use")
        if m is not None:
            result["m"] = m
        plot = visualization.save_confusion_matrix

    elif protocol == "logit":
        # The probe already produced one held-out logit per image.
        predicted = probe_predictions(scores)
        result.update(decision_rule="logit > 0", threshold=0.0, threshold_selection="fixed_zero")
        plot = visualization.save_probe_matrix

    elif protocol == "validation":
        # PatchCore fits one cutoff on the full validation set unless supplied.
        cutoff = fit_validation_threshold(actual, scores) if threshold is None else threshold
        if not np.isfinite(cutoff):
            raise ValueError("Expected a finite cutoff")
        predicted = (scores >= cutoff).astype(int)
        result.update(threshold=float(cutoff), decision_rule="anomaly_score >= threshold",
                      threshold_selection="best_f1_on_validation" if threshold is None else "user_supplied",
                      validation_count=len(rows), validation_good=int((actual == 0).sum()),
                      validation_defective=int(actual.sum()))
        plot = visualization.save_patchcore_matrix
    else:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")

    result.update(metrics(actual, predicted, scores))
    result.update(confusion_matrix=_matrix(result), class_order=["good", "defective"],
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
    _write_report(Path(output_dir), result, decisions, groups, plot)
    if protocol == "cross_fit":
        write_csv(Path(output_dir) / "scores.csv", rows)
    return result


def _write_report(output, result, decisions, groups, plot):
    """Write the files shared by all four experiments."""
    output.mkdir(parents=True, exist_ok=True)
    if result["cross_validation"]:
        write_csv(output / "fold_metrics.csv", result["folds"])
    write_csv(output / "predictions.csv", decisions)
    write_csv(output / "breakdowns.csv", groups)
    plot(result, output / "confusion_matrix.png")
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def confusion_counts(actual, predicted):
    """Keep good and defective in the same order, even for a single-class subset."""
    return confusion_matrix(actual, predicted, labels=[0, 1])


def probe_predictions(logits):
    """The fixed probe and its optional grid search both use a strict zero cutoff."""
    return (np.asarray(logits) > 0).astype(int)


def metrics(actual, predicted, scores):
    """Compute binary metrics for one fold or a complete set of predictions."""
    tn, fp, fn, tp = confusion_counts(actual, predicted).ravel().tolist()
    good = tn + fp
    defects = tp + fn
    return dict(
        n=len(actual),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),
        recall=tp / defects if defects else None,
        false_positive_rate=fp / good if good else None,
        accuracy=(tp + tn) / len(actual),
        tn=tn, fp=fp, fn=fn, tp=tp,
        auroc=float(roc_auc_score(actual, scores)) if good and defects else None,
        average_precision=float(average_precision_score(actual, scores)) if defects else None,
    )


def _matrix(stats):
    return [[stats["tn"], stats["fp"]], [stats["fn"], stats["tp"]]]


def breakdowns(rows):
    """Summarize errors after prediction. Leave undefined rates blank."""
    groups = defaultdict(list)
    for row in rows:
        category = row["category"]
        groups[("category", category, "", "")].append(row)
        match = re.search(r"(CAM\d+)-(\d{4})(\d{2})(\d{2})", row["image_id"])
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
    """Summarize held-out predictions for the two kNN detectors and the linear probe."""
    details = []
    for fold in range(5):
        held = folds == fold
        stats = metrics(actual[held], predicted[held], scores[held])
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
    result["per_fold"] = {str(row["held_out_fold"]): _matrix(row) for row in result["folds"]}
    result["per_category"] = {}
    for row in groups:
        if row["group"] == "category":
            result["per_category"][row["category"]] = dict(total=row["n"], misclassified=row["fp"] + row["fn"])


def _match_manifest(rows):
    """Use the published labels and folds, keeping the detector's image order."""
    remaining = {row["image_id"]: row for row in development_rows()}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="Recompute a kNN report from saved scores")
    replay.add_argument("--scores", required=True, type=Path)
    replay.add_argument("--output-dir", required=True, type=Path)
    replay.add_argument("--method", required=True, help="Detector name for the figure and report")
    replay.add_argument("--k", type=int, default=4, help="Number of neighbors used for scoring")
    replay.add_argument("--m", type=int, help="Number of top patches, omit for whole-coin scores")

    pair = commands.add_parser("compare", help="Compare I-JEPA and ResNet-18 predictions by coin")
    pair.add_argument("--ijepa", type=Path, default=Path("results/ijepa_patch_knn/local"))
    pair.add_argument("--resnet18", type=Path, default=Path("results/resnet18_global_knn/local"))
    pair.add_argument("--output", type=Path, default=Path("results/paired_comparison.local.csv"))

    args = parser.parse_args(argv)
    if args.command == "compare":
        rows = compare(args.ijepa, args.resnet18, args.output)
        print(f"Paired {rows[0]['n']} held-out decisions in {args.output}")
    else:
        result = evaluate(read_csv(args.scores), args.output_dir, method=args.method, k=args.k, m=args.m)
        print(f"{args.method} pooled F1 {result['f1']:.2%}")
        print(f"Confusion matrix (rows actual, good then defective) {result['confusion_matrix']}")


if __name__ == "__main__":
    main()
