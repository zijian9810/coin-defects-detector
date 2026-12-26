"""Fit illumination targets on training images and correct full-resolution RGB photographs."""
from functools import lru_cache

import numpy as np
from scipy.stats import rankdata

from .preprocess import CORNER_SIZE, estimate_geometry

LUMA = np.array([0.299, 0.587, 0.114])
EPS = 1e-8

METHODS = {"B0": None, "B1": "mean", "B2": "mean_std", "B3": "rgb",
           "B4": "histogram", "B5": "background"}


def luminance(image):
    """Compute Y for an RGB image or a stack of patches, preserving floating-point values."""
    rgb = np.asarray(image, dtype=np.float64)
    if not rgb.ndim or rgb.shape[-1] != 3:
        raise ValueError("Expected RGB values on the last axis")
    return rgb @ LUMA


def _rgb(image):
    """Check the original image before fitting or applying a correction."""
    rgb = np.asarray(image, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected an RGB image with shape (height, width, 3)")
    if not (rgb.min() >= 0 and rgb.max() <= 255):
        raise ValueError("Expected original RGB values in the range 0–255")
    return rgb


def _background(rgb, geometry, corner_size):
    if geometry is None:
        geometry = estimate_geometry(rgb, corner_size=corner_size)
    if geometry.coin_mask.shape != rgb.shape[:2] or geometry.corner_size != corner_size:
        raise ValueError("Geometry must match the image and reference corner size")
    return geometry.background_mask


@lru_cache(maxsize=2)
def _quadratic_terms(shape):
    """Reuse the same six coordinate columns for photographs of a given size."""
    height, width = shape
    x, y = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], axis=-1)


def _statistics(rgb, method, corner_size, geometry):
    """Use the same measurement for each training image and each image to correct."""
    if method == "rgb":
        return dict(mean=rgb.mean(axis=(0, 1)), std=rgb.std(axis=(0, 1)))

    if method in ("background_std", "background_color"):
        exterior = rgb[_background(rgb, geometry, corner_size)]
        if method == "background_std":
            return dict(std=luminance(exterior).std())
        channels = exterior.mean(axis=0)
        if channels.min() <= EPS:
            raise ValueError("Background color requires three nonzero channel means")
        return dict(color=channels / channels.sum())

    y = luminance(rgb)
    if method == "mean":
        return dict(mean=y.mean())
    if method == "mean_std":
        return dict(mean=y.mean(), std=y.std())
    if method == "histogram":
        return dict(quantiles=np.sort(y, axis=None))
    if method in ("background", "quadratic"):
        mask = _background(rgb, geometry, corner_size)
        return dict(mean=y[mask].mean())
    raise ValueError(f"Unknown correction method {method}")


def fit_reference(images, method, *, corner_size=CORNER_SIZE, geometries=None):
    """Average per-image statistics from one source's training folds only.

    Supply a generator of original RGB images to keep memory use bounded.
    Optional geometries must follow the same order as the training images.
    Background gain and quadratic correction share the training background mean.
    """
    name = METHODS.get(method, method)
    if name is None:
        return {}
    if corner_size < 1:
        raise ValueError("Corner size must be positive")

    totals = {}
    count = 0
    if geometries is None:
        pairs = ((image, None) for image in images)
    else:
        pairs = zip(images, geometries, strict=True)
    for image, geometry in pairs:
        stats = _statistics(_rgb(image), name, corner_size, geometry)
        for key, value in stats.items():
            if key == "quantiles" and count and value.size != totals[key].size:
                raise ValueError("Histogram reference images must have the same pixel count")
            totals[key] = totals.get(key, 0) + value
        count += 1
    if not count:
        raise ValueError("Expected at least one training image")
    reference = {key: value / count for key, value in totals.items()}
    reference.update(method=method, corner_size=corner_size)
    return reference


def correct_illumination(image, method=None, reference=None, *, geometry=None):
    """Correct all RGB pixels before masking, without clipping or rounding.

    None keeps the original. Mean and background use a single gain. Mean_std
    matches luminance and contrast, rgb matches each channel separately and
    histogram matches luminance ranks. Background_std uses exterior contrast
    and background_color uses exterior RGB fractions. Quadratic adds the same
    background-derived offset to all channels. Reuse the original mask via geometry.
    """
    rgb = _rgb(image)
    name = METHODS.get(method, method)
    if name is None:
        return rgb.copy()
    if reference is None:
        raise ValueError(f"Expected a training reference for {method}")
    fitted = reference.get("method", method)
    if METHODS.get(fitted, fitted) != name:
        raise ValueError(f"Reference for {fitted} cannot be used with {method}")

    if name == "histogram":
        # Equal luminances share a rank. Apply the same offset to all three channels.
        y = luminance(rgb)
        target = reference["quantiles"]
        ranks = (rankdata(y) - 0.5) / y.size
        matched = np.interp(ranks, (np.arange(target.size) + 0.5) / target.size, target)
        return rgb + (matched.reshape(y.shape) - y)[..., None]

    corner_size = reference.get("corner_size", CORNER_SIZE)
    if name == "background_std":
        # Scale contrast about this photograph's own background mean.
        y = luminance(rgb[_background(rgb, geometry, corner_size)])
        mean, std = y.mean(), y.std()
        if std <= EPS:
            if reference["std"] <= EPS:
                return rgb.copy()
            raise ValueError("Cannot match a nonzero contrast from a flat background")
        return mean + (rgb - mean) * (reference["std"] / std)

    if name == "background_color":
        # Match channel fractions while preserving the sum of background means.
        color = _statistics(rgb, name, corner_size, geometry)["color"]
        return rgb * (reference["color"] / color)

    if name == "quadratic":
        # Fit the exterior only, then evaluate the surface over the entire frame.
        mask = _background(rgb, geometry, corner_size)
        terms = _quadratic_terms(mask.shape)
        beta, _, rank, _ = np.linalg.lstsq(terms[mask], luminance(rgb[mask]), rcond=None)
        if rank < 6:
            raise ValueError("Insufficient background for a quadratic fit")
        offset = reference["mean"] - terms @ beta
        return rgb + offset[..., None]

    stats = _statistics(rgb, name, corner_size, geometry)
    if name in ("mean", "background"):
        if stats["mean"] <= EPS:
            raise ValueError("Cannot estimate gain from a black region")
        return rgb * (reference["mean"] / stats["mean"])

    # mean_std uses one scale and offset for all channels. rgb uses one pair per channel.
    if np.any(stats["std"] < EPS):
        raise ValueError("Cannot match contrast in a constant channel")
    scale = reference["std"] / stats["std"]
    return (rgb - stats["mean"]) * scale + reference["mean"]
