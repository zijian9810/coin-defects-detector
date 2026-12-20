"""Measure binary predictions and draw confusion matrices. Class 1 is positive."""

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def confusion_counts(actual, predicted):
    """Keep both classes in the matrix even when one is absent."""
    if not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Expected binary labels and predictions")
    return confusion_matrix(actual, predicted, labels=[0, 1])


def evaluate(actual, predicted, scores):
    """Use supplied decisions for classification metrics and raw scores for ranking."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    scores = np.asarray(scores, dtype=float)
    if actual.ndim != 1 or not actual.size or not (actual.shape == predicted.shape == scores.shape):
        raise ValueError("Expected one label, prediction and score per sample")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    counts = confusion_counts(actual, predicted)
    tn, fp, fn, tp = counts.ravel().tolist()
    negatives = tn + fp
    positives = tp + fn
    return dict(
        n=len(actual),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        precision=tp / max(tp + fp, 1),
        recall=tp / positives if positives else None,
        false_positive_rate=fp / negatives if negatives else None,
        accuracy=(tp + tn) / len(actual),
        tn=tn, fp=fp, fn=fn, tp=tp, confusion_matrix=counts.tolist(),
        auroc=float(roc_auc_score(actual, scores)) if negatives and positives else None,
        average_precision=float(average_precision_score(actual, scores)) if positives else None,
    )


# Keep the original array-based API available to existing notebooks.
metrics = evaluate


def draw_matrix(ax, counts, *, labels=("0", "1"), maximum=None, percentages=False, unit="samples"):
    """Draw counts with actual classes on rows and predictions on columns."""
    counts = np.asarray(counts)
    maximum = maximum or counts.max()
    ax.imshow(counts, cmap="Blues", vmin=0, vmax=maximum)
    rows = [f"{name}\n({total} {unit})" for name, total in zip(labels, counts.sum(axis=1))]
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


def save_confusion_matrix(result, path, *, labels=("0", "1"), title="Confusion matrix",
                          unit="samples", f1_label="F1"):
    """Save the counts and row percentages from evaluate()."""
    summary = [f"{result['n']} {unit}", f"{f1_label} {result['f1']:.2%}"]
    if result["auroc"] is not None:
        summary.append(f"AUROC {result['auroc']:.2%}")

    fig = Figure(figsize=(7.5, 6), layout="constrained")
    ax = fig.subplots()
    draw_matrix(ax, result["confusion_matrix"], labels=labels, percentages=True, unit=unit)
    fig.suptitle(title, weight="bold", fontsize=15)
    ax.set_title(" · ".join(summary), fontsize=12, pad=12)
    fig.savefig(path, dpi=175)
