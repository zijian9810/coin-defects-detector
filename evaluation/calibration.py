"""Choose a defect cutoff by maximizing F1."""

import numpy as np
from sklearn.metrics import precision_recall_curve


def fit_threshold(actual, scores):
    """Try each distinct score. The higher cutoff wins an F1 tie."""
    actual = np.asarray(actual)
    scores = np.asarray(scores, dtype=float)
    if scores.shape != actual.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per label")
    if set(actual) != {0, 1}:
        raise ValueError("Calibration requires both good and defective images")

    defects = actual.sum()
    best_f1 = -1
    for cutoff in np.unique(scores):  # Ascending, so equality keeps the higher cutoff.
        predicted = scores >= cutoff
        true_positives = actual[predicted].sum()
        f1 = 2 * true_positives / (defects + predicted.sum())
        if f1 >= best_f1:
            best_f1 = f1
            best_cutoff = cutoff
    return float(best_cutoff)


def fit_fold_thresholds(actual, scores, folds):
    """Choose each image's cutoff using only the other four folds."""
    actual = np.asarray(actual)
    scores = np.asarray(scores, dtype=float)
    folds = np.asarray(folds)
    if actual.ndim != 1 or not (actual.shape == scores.shape == folds.shape):
        raise ValueError("Expected one label, score and fold per image")
    if set(folds) != set(range(5)):
        raise ValueError("Expected folds 0 through 4")

    cutoffs = np.empty_like(scores)
    for fold in range(5):
        held_out = folds == fold
        cutoffs[held_out] = fit_threshold(actual[~held_out], scores[~held_out])
    return cutoffs


def fit_validation_threshold(actual, scores):
    """Fit one validation cutoff. The lower cutoff wins an F1 tie."""
    precision, recall, thresholds = precision_recall_curve(actual, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1)])
