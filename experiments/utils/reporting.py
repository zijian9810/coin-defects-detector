"""Save coin experiment reports from completed predictions."""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from coin_data.dataset import write_csv
from evaluation import evaluation


def save_report(rows, output_dir, *, method, score_column="anomaly_score", metadata=None, fold_details=None):
    """Save metrics, predictions, group breakdowns and a confusion matrix."""
    actual = np.array([row["actual"] for row in rows])
    predicted = np.array([row["predicted"] for row in rows])
    scores = np.array([row[score_column] for row in rows], dtype=float)
    result = dict(metadata or {})
    result.update(evaluation.evaluate(actual, predicted, scores))
    result.update(method=method, cross_validation=fold_details is not None, final_test_evaluated=False,
                  class_order=["good", "defective"], matrix_rows="actual", matrix_columns="predicted",
                  metrics_scope="validation set")

    if fold_details is not None:
        folds = np.array([row["fold"] for row in rows])
        result.update(_fold_summary(actual, predicted, scores, folds, fold_details))

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "predictions.csv", rows)
    if fold_details is not None:
        write_csv(output / "fold_metrics.csv", result["folds"])
    groups = list(breakdowns(rows))
    if groups:
        write_csv(output / "breakdowns.csv", groups)
    evaluation.save_confusion_matrix(
        result, output / "confusion_matrix.png", labels=result["class_order"],
        title=f"{method} · Confusion matrix", unit="images", f1_label="Defect F1",
    )
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def _fold_summary(actual, predicted, scores, folds, fold_details):
    """Report the metrics and settings for each held-out fold."""
    if set(folds) != set(fold_details):
        raise ValueError("Fold details must match the predictions")
    details = []
    for fold, settings in sorted(fold_details.items()):
        held = folds == fold
        stats = evaluation.evaluate(actual[held], predicted[held], scores[held])
        del stats["confusion_matrix"]  # The CSV already has tn, fp, fn and tp.
        stats.update(held_out_fold=int(fold), **settings)
        details.append(stats)

    f1 = [row["f1"] for row in details]
    return dict(folds=details, mean_fold_f1=float(np.mean(f1)), sd_fold_f1=float(np.std(f1, ddof=1)),
                metrics_scope="pooled held-out development predictions")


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
        tn, fp, fn, tp = evaluation.confusion_counts(
            [r["actual"] for r in subset], [r["predicted"] for r in subset]
        ).ravel().tolist()
        yield dict(
            group=group, category=category, date=date, camera=camera, n=len(subset),
            tn=tn, fp=fp, fn=fn, tp=tp,
            recall=tp / (tp + fn) if tp + fn else "",
            false_positive_rate=fp / (fp + tn) if fp + tn else "",
        )
