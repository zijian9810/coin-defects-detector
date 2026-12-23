"""Measure full-resolution coin photographs and test what their corners predict."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from coin_data.cache import DEFAULT_CACHE, cached_folder, file_info
from coin_data.dataset import MANIFEST, image_id, read_csv, write_csv
from coin_data.illumination import correct_illumination, fit_reference, luminance
from coin_data.preprocess import CORNER_SIZE, coin_mask, extract_corners
from evaluation.evaluation import metrics
from experiments.utils.background_features import extract_background_features

SOURCES = ("circulation", "production")
METHODS = ("original", "mean", "mean_std", "rgb", "histogram", "background")
FEATURES = ("A1", "A2", "A3", "A4", "A5", "combined", "baseline")


def load_rows(manifest=MANIFEST):
    """Keep the published order, including source and date from the filename."""
    rows = []
    for row in read_csv(manifest):
        name = image_id(row["path"])
        date = name.rsplit("-", 1)[-1][:8]
        rows.append(dict(image_id=name, source=row["source"], category=row["category"],
                         label=int(row["label"]), fold=int(row["fold"]), date=date))
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate development image")
    if {r["source"] for r in rows} != set(SOURCES):
        raise ValueError("Expected both development sources")
    for source in SOURCES:
        groups = {(r["fold"], r["label"]) for r in rows if r["source"] == source}
        if groups != {(k, y) for k in range(5) for y in (0, 1)}:
            raise ValueError(f"Expected both classes in each {source} fold")
    return rows


def read_image(root, row):
    """Read the original RGB pixels, including the exterior of the coin."""
    with Image.open(root / row["image_id"]) as image:
        return np.array(image.convert("RGB"))


def fold_reference(images, folds, held, method):
    """Estimate one source's target using only the other four folds."""
    training = (image for image, fold in zip(images, folds, strict=True) if fold != held)
    return fit_reference(training, None if method == "original" else method)


def _measure(rgb, mask, features):
    """Keep out-of-range pixels in the measurements. Only previews are clipped."""
    low = (rgb < 0).any(axis=2)
    high = (rgb > 255).any(axis=2)
    return dict(corner_mean=features["A1"][0], coin_mean=luminance(rgb)[mask].mean(),
                below_zero=low.mean(), above_255=high.mean(), outside=(low | high).mean())


def _prepare_source(root, rows, folder, workers):
    # Reuse the original geometry across all six methods, even for very dark defects.
    images = [read_image(root, row) for row in rows]
    masks = [np.asarray(coin_mask(Image.fromarray(image)), dtype=bool) for image in images]
    folds = np.array([row["fold"] for row in rows])
    source = rows[0]["source"]

    def prepare_fold(held):
        measurements = []
        for method in METHODS:
            ref = fold_reference(images, folds, held, method)
            groups = {key: [] for key in FEATURES}
            for i, image in enumerate(images):
                rgb = image if method == "original" else correct_illumination(image, method, ref)
                features = extract_background_features(extract_corners(rgb))
                for key in FEATURES:
                    groups[key].append(features[key])
                if folds[i] == held:
                    stats = _measure(rgb, masks[i], features)
                    measurements.append(dict(**rows[i], method=method, **stats))

            # Keep the training and validation features under the same fitted reference.
            np.savez(folder / f"{source}-{held}-{method}.npz", **groups, **ref)
        return measurements

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [row for fold in pool.map(prepare_fold, range(5)) for row in fold]


def prepare(root, rows, cache_dir=DEFAULT_CACHE, *, workers=3):
    """Cache fold-specific features, targets and one held-out measurement per image/method."""
    root = Path(root)
    settings = dict(version=1, methods=METHODS, corner_size=CORNER_SIZE, rows=rows,
                    files=[file_info(root / row["image_id"]) for row in rows])

    def build(folder):
        measured = []
        for source in SOURCES:
            subset = [row for row in rows if row["source"] == source]
            measured.extend(_prepare_source(root, subset, folder, workers))
        write_csv(folder / "measurements.csv", measured, lineterminator="\n")

    return cached_folder(Path(cache_dir) / "background_bias", settings, build)


def corrected_image(root, row, folder, method):
    """Reproduce a held-out image with the exact target used for its measurements."""
    image = read_image(root, row)
    if method == "original":
        return image
    path = folder / f"{row['source']}-{row['fold']}-{method}.npz"
    with np.load(path) as data:
        ref = {key: data[key] for key in ("mean", "std", "quantiles") if key in data}
    return correct_illumination(image, method, ref)


def predict_fold(x, y, held):
    """Fit both the scaler and the classifier on training rows only."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", max_iter=2000))
    model.fit(x[~held], y[~held])
    return model.predict_proba(x[held])[:, 1]


def _scores(y, probability):
    result = metrics(y, probability > 0.5, probability)
    del result["confusion_matrix"]  # The CSV already has all four counts.
    return result


@threadpool_limits.wrap(limits=1)
def classify(rows, folder):
    """Fit one corner probe per source, correction, feature group and held-out fold."""
    if json.loads((folder / "settings.json").read_text())["rows"] != rows:
        raise ValueError("Cached photographs or fold assignments differ from the input rows")
    results = []
    for source in SOURCES:
        subset = [row for row in rows if row["source"] == source]
        folds = np.array([row["fold"] for row in subset])
        y = np.array([row["label"] for row in subset])
        for method in METHODS:
            scores = {key: np.empty(len(y)) for key in FEATURES}
            for k in range(5):
                held = folds == k
                with np.load(folder / f"{source}-{k}-{method}.npz") as data:
                    for key in FEATURES:
                        scores[key][held] = predict_fold(data[key], y, held)

            for key, p in scores.items():
                config = dict(source=source, method=method, features=key)
                for k in range(5):
                    held = folds == k
                    results.append(dict(**config, fold=k, **_scores(y[held], p[held])))
                results.append(dict(**config, fold="pooled", **_scores(y, p)))
    return results
