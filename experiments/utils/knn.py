"""Match coins to good references and compare the two kNN experiments."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_distances

from coin_data.cache import DEFAULT_CACHE
from coin_data.dataset import FAMILIES, development_rows, match_manifest, read_csv, write_csv
from coin_data.preprocess import FACES
from evaluation.calibration import fit_fold_thresholds, fit_threshold
from experiments.utils.reporting import save_report


def face_groups(features, faces, n_reference, k, feature_shape):
    """Return row indices within each split, grouped by coin face."""
    if features.shape != (len(faces), *feature_shape):
        raise ValueError(f"Expected features of shape {feature_shape} for each coin")
    if k < 1 or not np.isin(faces, FACES).all():
        raise ValueError("Expected a positive k and a known face for every coin")

    groups = []
    for face in FACES:
        refs = np.flatnonzero(faces[:n_reference] == face)
        queries = np.flatnonzero(faces[n_reference:] == face)
        if len(queries) == 0:
            continue
        if len(refs) < k:
            raise ValueError(f"Fewer than {k} good references for {face}")
        groups.append((refs, queries))
    return groups


def cosine_knn(bank, queries, k):
    """Return each query's k smallest distances and the matching bank indices."""
    distances = cosine_distances(queries.astype(float), bank.astype(float))
    # Stable sorting gives the earlier reference priority when distances tie.
    indices = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(distances, indices, axis=1), indices


def _settings(k, m):
    return {name: value for name, value in (("k", k), ("m", m)) if value is not None}


def report_scores(rows, output_dir, *, method, score_column="anomaly_score", metadata=None):
    """Apply each held-out fold's cutoff and save the scores for later replay."""
    if any(folder in str(row.get("image_id", "")) for row in rows for folder in FAMILIES):
        rows = match_manifest(rows)
    actual = np.array([row["actual"] for row in rows])
    scores = np.array([row[score_column] for row in rows], dtype=float)
    folds = np.array([row["fold"] for row in rows])
    cutoffs = fit_fold_thresholds(actual, scores, folds)
    decisions = [
        dict(row, threshold=float(cutoff), predicted=int(score >= cutoff))
        for row, score, cutoff in zip(rows, scores, cutoffs, strict=True)
    ]

    fold_details = {}
    for fold in range(5):
        held = folds == fold
        fold_details[fold] = dict(threshold=float(cutoffs[held][0]), calibration_n=int((~held).sum()))

    details = dict(metadata or {})
    if score_column != "anomaly_score":
        details["score_column"] = score_column
    details.update(decision_rule=f"{score_column} >= threshold",
                   threshold_selection="maximize defective-class F1 on four folds, higher cutoff wins ties",
                   final_threshold=fit_threshold(actual, scores),
                   final_threshold_scope=f"all {len(rows)} development images for future use")
    result = save_report(decisions, output_dir, method=method, score_column=score_column,
                         metadata=details, fold_details=fold_details)
    write_csv(Path(output_dir) / "scores.csv", rows)
    return result


def report_knn(rows, prepared, info, output, *, method, k, m=None):
    """Save the feature index and report development scores for either kNN experiment."""
    results = report_scores(rows, output, method=method, metadata=_settings(k, m))
    n = len(prepared.index) - len(rows)
    write_csv(output / "image_index.csv", [
        dict(index=i, split="reference" if i < n else "development", **row)
        for i, row in enumerate(prepared.index)
    ])
    info.update(input_cache=prepared.directory.name, n_reference=n)
    (output / "features.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Pooled F1 {results['f1']:.4%}, matrix {results['confusion_matrix']}. See {output}")
    return results


def replay(scores, output_dir, *, method, score_column="anomaly_score", metadata=None):
    """Recreate a five-fold report from saved anomaly scores."""
    rows = read_csv(scores)
    for row in rows:
        row["actual"] = int(row["actual"])
        row["fold"] = int(row["fold"])
        row[score_column] = float(row[score_column])
    result = report_scores(rows, output_dir, method=method, score_column=score_column, metadata=metadata)
    print(f"{method} pooled F1 {result['f1']:.2%}")
    print(f"Confusion matrix (rows actual, good then defective) {result['confusion_matrix']}")
    return result


def _read_predictions(folder):
    """Index saved kNN decisions by image ID so the file order doesn't matter."""
    report = json.loads((folder / "results.json").read_text())
    if "k" not in report:
        raise ValueError("Paired kNN comparison requires the neighbor count. Pass --k during replay.")
    thresholds = {row["held_out_fold"]: row["threshold"] for row in report["folds"]}
    score_column = report.get("score_column", "anomaly_score")
    rows = match_manifest(read_csv(folder / "predictions.csv"))
    for row in rows:
        cutoff = thresholds[row["fold"]]
        score = float(row[score_column])
        row["predicted"] = int(row["predicted"])
        if float(row["threshold"]) != cutoff or row["predicted"] != int(score >= cutoff):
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

    pair = commands.add_parser("compare", help="Compare I-JEPA and ResNet-18 predictions by coin")
    pair.add_argument("--ijepa", type=Path, default=DEFAULT_CACHE / "ijepa_patch_knn")
    pair.add_argument("--resnet18", type=Path, default=DEFAULT_CACHE / "resnet18_global_knn")
    pair.add_argument("--output", type=Path, default=DEFAULT_CACHE / "paired_comparison.csv")

    rerun = commands.add_parser("replay", help=replay.__doc__)
    rerun.add_argument("--scores", required=True, type=Path)
    rerun.add_argument("--score-column", default="anomaly_score", help="Column containing the raw score")
    rerun.add_argument("--output-dir", required=True, type=Path)
    rerun.add_argument("--method", required=True, help="Detector name for the figure and report")
    rerun.add_argument("--k", type=int, help="Neighbor count, required for paired kNN comparison")
    rerun.add_argument("--m", type=int, help="Number of top patches, omit for whole-coin scores")

    args = parser.parse_args(argv)
    if args.command == "compare":
        rows = compare(args.ijepa, args.resnet18, args.output)
        print(f"Paired {rows[0]['n']} held-out decisions in {args.output}")
    else:
        replay(args.scores, args.output_dir, method=args.method,
               score_column=args.score_column, metadata=_settings(args.k, args.m))


if __name__ == "__main__":
    main()
