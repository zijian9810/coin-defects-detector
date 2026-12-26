"""Compare background, full image and coin probes on paired five-fold splits."""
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
from coin_data.preprocess import CORNER_SIZE, estimate_geometry
from evaluation.evaluation import metrics
from experiments.utils.background_features import REGIONS, extract_region_features

SOURCES = ("circulation", "production")
# Each feature has exactly one correction and its own uncorrected baseline.
PAIRS = {"A1": "background", "A2": "background_std",
         "A3": "background_color", "A4": "quadratic"}
METHODS = ("original", *PAIRS.values())
FEATURES = tuple(PAIRS)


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


def fold_reference(images, folds, held, method, *, geometries=None):
    """Estimate one source's target using only the other four folds."""
    def training(values):
        return (v for v, fold in zip(values, folds, strict=True) if fold != held)

    method = None if method == "original" else method
    selected = None if geometries is None else training(geometries)
    return fit_reference(training(images), method, geometries=selected)


def _measure(rgb, mask):
    """Keep out-of-range pixels in the measurements. Only previews are clipped."""
    low = (rgb < 0).any(axis=2)
    high = (rgb > 255).any(axis=2)
    y = luminance(rgb)
    return dict(background_mean=y[~mask].mean(), full_mean=y.mean(), coin_mean=y[mask].mean(),
                below_zero=low.mean(), above_255=high.mean(), outside=(low | high).mean())


def _prepare_source(root, rows, folder, workers, methods):
    # Hold the original rim fixed across corrections and folds.
    images = [read_image(root, row) for row in rows]
    geometries = [estimate_geometry(image) for image in images]
    folds = np.array([row["fold"] for row in rows])
    source = rows[0]["source"]

    def prepare_fold(held):
        measurements = []
        for method in methods:
            ref = fold_reference(images, folds, held, method, geometries=geometries)
            keys = [key for key, correction in PAIRS.items()
                    if method == "original" or method == correction]
            groups = {key: [] for key in keys}
            for i, (image, geometry) in enumerate(zip(images, geometries, strict=True)):
                rgb = image if method == "original" else correct_illumination(
                    image, method, ref, geometry=geometry
                )
                for key, values in extract_region_features(rgb, geometry, keys).items():
                    groups[key].append(values)
                if folds[i] == held:
                    stats = _measure(rgb, geometry.coin_mask)
                    measurements.append(dict(**rows[i], method=method, **stats))

            # Keep the training and validation features under the same fitted reference.
            np.savez(folder / f"{source}-{held}-{method}.npz", **groups, **ref)
        return measurements

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [row for fold in pool.map(prepare_fold, range(5)) for row in fold]


def prepare(root, rows, cache_dir=DEFAULT_CACHE, *, workers=3, methods=METHODS):
    """Cache fold-specific features, targets and one held-out measurement per image/method."""
    root = Path(root)
    methods = tuple(methods)
    if not methods or not set(methods).issubset(METHODS):
        raise ValueError("Expected one or more supported illumination methods")
    settings = dict(version=3, regions=REGIONS, methods=methods, corner_size=CORNER_SIZE, rows=rows,
                    files=[file_info(root / row["image_id"]) for row in rows])

    def build(folder):
        measured = []
        for source in SOURCES:
            subset = [row for row in rows if row["source"] == source]
            measured.extend(_prepare_source(root, subset, folder, workers, methods))
        write_csv(folder / "measurements.csv", measured, lineterminator="\n")

    return cached_folder(Path(cache_dir) / "background_bias", settings, build)


def corrected_image(root, row, folder, method):
    """Reproduce a held-out image with the exact target used for its measurements."""
    image = read_image(root, row)
    if method == "original":
        return image
    path = folder / f"{row['source']}-{row['fold']}-{method}.npz"
    with np.load(path) as data:
        ref = {key: data[key] for key in ("mean", "std", "color") if key in data}
    return correct_illumination(image, method, ref)


def predict_fold(x, y, held):
    """Fit both the scaler and the classifier on training rows only."""
    model = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=2000))
    model.fit(x[~held], y[~held])
    return model.predict_proba(x[held])[:, 1]


def _scores(y, probability):
    result = metrics(y, probability > 0.5, probability)
    del result["confusion_matrix"]  # The CSV already has all four counts.
    return result


def paired_folds(rows, folder, key, region="background"):
    """Load one source's original and corrected features for the same five splits."""
    index = REGIONS.index(region)
    source = rows[0]["source"]
    folds = np.array([row["fold"] for row in rows])
    for k in range(5):
        with (
            np.load(folder / f"{source}-{k}-original.npz") as before,
            np.load(folder / f"{source}-{k}-{PAIRS[key]}.npz") as after,
        ):
            yield folds == k, before[key][:, index], after[key][:, index]


@threadpool_limits.wrap(limits=1)
def classify(rows, folder):
    """Fit separate logistic models before and after each matched correction."""
    settings = json.loads((folder / "settings.json").read_text())
    if settings.get("regions") != list(REGIONS):
        raise ValueError("Rebuild the cache for the three-region comparison")
    if settings["rows"] != rows:
        raise ValueError("Cached photographs or fold assignments differ from the input rows")
    if "original" not in settings["methods"]:
        raise ValueError("Paired comparisons require the original photographs")

    results = []
    for source in SOURCES:
        subset = [row for row in rows if row["source"] == source]
        folds = np.array([row["fold"] for row in subset])
        y = np.array([row["label"] for row in subset])
        for key, method in PAIRS.items():
            if method not in settings["methods"]:
                continue
            for region in REGIONS:
                before, after = np.empty(len(y)), np.empty(len(y))
                for held, raw, corrected in paired_folds(subset, folder, key, region):
                    before[held] = predict_fold(raw, y, held)
                    after[held] = predict_fold(corrected, y, held)

                for name, scores in (("original", before), (method, after)):
                    config = dict(source=source, region=region, method=name, features=key)
                    for k in range(5):
                        held = folds == k
                        results.append(dict(**config, fold=k, **_scores(y[held], scores[held])))
                    results.append(dict(**config, fold="pooled", **_scores(y, scores)))
    return results
