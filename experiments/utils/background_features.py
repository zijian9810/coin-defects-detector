"""Measure matched A1-A4 features on actual pixels in each image region."""
import numpy as np

from coin_data.illumination import EPS, luminance

REGIONS = ("background", "full", "coin")


def _features(rgb, y, parts, keys, mask=None):
    """A1 and A3 weight pixels equally. A2 and A4 use the four quadrants."""
    values = {}
    if "A1" in keys:
        pixels = y if mask is None else y[mask]
        values["A1"] = np.array([pixels.mean()])
    if "A2" in keys:
        values["A2"] = np.array([np.mean([part.std() for part in parts])])
    if "A3" in keys:
        pixels = rgb if mask is None else rgb[mask]
        color = pixels.reshape(-1, 3).mean(axis=0)
        total = color.sum()
        values["A3"] = color[:2] / total if abs(total) > EPS else np.zeros(2)
    if "A4" in keys:
        tl, tr, bl, br = [part.mean() for part in parts]
        total = tl + tr + bl + br
        differences = np.array([tl + bl - tr - br, tl + tr - bl - br, tl + br - tr - bl])
        values["A4"] = differences / total if abs(total) > EPS else np.zeros(3)
    return values


def extract_region_features(image, geometry, keys=("A1", "A2", "A3", "A4")):
    """Stack background, full-frame and coin measurements in REGIONS order."""
    rgb = np.asarray(image, dtype=np.float64)
    coin = geometry.coin_mask
    if rgb.shape != (*coin.shape, 3):
        raise ValueError("Expected an RGB image matching the original geometry")
    y = luminance(rgb)
    # Pixel coordinates less than the original center are on the left or top.
    cx, cy = np.ceil(geometry.rim_center).astype(int)
    quadrants = (np.s_[:cy, :cx], np.s_[:cy, cx:], np.s_[cy:, :cx], np.s_[cy:, cx:])
    groups = []
    masks = {"background": ~coin, "full": None, "coin": coin}
    for region in REGIONS:
        mask = masks[region]
        parts = []
        if "A2" in keys or "A4" in keys:
            parts = [y[q] if mask is None else y[q][mask[q]] for q in quadrants]
            if any(part.size == 0 for part in parts):
                raise ValueError(f"Empty quadrant in {region}")
        groups.append(_features(rgb, y, parts, keys, mask))
    return {key: np.stack([group[key] for group in groups]) for key in keys}


def extract_background_features(corners, keys=("A1", "A2", "A3", "A4")):
    """Keep the four-patch interface for earlier corner-only analyses."""
    corners = np.asarray(corners, dtype=np.float64)
    if corners.ndim != 4 or corners.shape[0] != 4 or corners.shape[-1] != 3:
        raise ValueError("Expected four RGB corners")
    if min(corners.shape[1:3]) < 2:
        raise ValueError("Expected at least 2 x 2 pixels per corner")
    y = luminance(corners)
    return _features(corners, y, y, keys)
