"""Fit illumination targets on training images and correct full-resolution RGB photographs."""
import numpy as np
from scipy.stats import rankdata

from .preprocess import CORNER_SIZE, background_mask

LUMA = np.array([0.299, 0.587, 0.114])
EPS = 1e-8

# The original background notebook uses B0–B5 for these corrections.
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


def _statistics(rgb, method, corner_size):
    """Use the same measurement for each training image and each image to correct."""
    if method == "rgb":
        return dict(mean=rgb.mean(axis=(0, 1)), std=rgb.std(axis=(0, 1)))

    y = luminance(rgb)
    if method == "mean":
        return dict(mean=y.mean())
    if method == "mean_std":
        return dict(mean=y.mean(), std=y.std())
    if method == "histogram":
        return dict(quantiles=np.sort(y, axis=None))
    if method == "background":
        mask = background_mask(rgb, corner_size)
        return dict(mean=y[mask].mean())
    raise ValueError(f"Unknown correction method {method}")


def fit_reference(images, method, *, corner_size=CORNER_SIZE):
    """Average per-image statistics from one source's training folds only.

    Supply a generator of original RGB images to keep memory use bounded.
    Histogram matching averages sorted luminances at each pixel rank.
    """
    name = METHODS.get(method, method)
    if name is None:
        return {}
    if corner_size < 1:
        raise ValueError("Corner size must be positive")

    totals = {}
    count = 0
    for image in images:
        stats = _statistics(_rgb(image), name, corner_size)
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


def correct_illumination(image, method=None, reference=None):
    """Correct all RGB pixels before masking, without clipping or rounding.

    None keeps the original. Mean and background use a single gain. Mean_std
    matches luminance and contrast, rgb matches each channel separately and
    histogram matches luminance ranks. A fixed target such as {"mean": 45.0}
    also works for mean matching.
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

    stats = _statistics(rgb, name, reference.get("corner_size", CORNER_SIZE))
    if name in ("mean", "background"):
        if stats["mean"] <= EPS:
            raise ValueError("Cannot estimate gain from a black region")
        return rgb * (reference["mean"] / stats["mean"])

    # mean_std uses one scale and offset for all channels. rgb uses one pair per channel.
    if np.any(stats["std"] < EPS):
        raise ValueError("Cannot match contrast in a constant channel")
    scale = reference["std"] / stats["std"]
    return (rgb - stats["mean"]) * scale + reference["mean"]
