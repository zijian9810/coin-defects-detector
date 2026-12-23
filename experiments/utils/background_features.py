"""Measure brightness, color, lighting differences and texture in four RGB corners."""
import numpy as np

from coin_data.illumination import EPS, luminance


def extract_background_features(corners):
    """Return A1–A5, their nine features together and the original 24 RGB statistics."""
    corners = np.asarray(corners, dtype=np.float64)
    if corners.ndim != 4 or corners.shape[0] != 4 or corners.shape[-1] != 3:
        raise ValueError("Expected four RGB corners")
    if min(corners.shape[1:3]) < 2:
        raise ValueError("Expected four RGB corners of at least 2 × 2 pixels")

    # A1 and A2 measure brightness and variation within each corner.
    y = luminance(corners)
    means = y.mean(axis=(1, 2))
    stds = y.std(axis=(1, 2))

    # A3 uses the color of the average background pixel.
    rgb_means = corners.mean(axis=(1, 2))
    rgb = rgb_means.mean(axis=0)
    total_rgb = rgb.sum()
    color = rgb[:2] / total_rgb if abs(total_rgb) > EPS else np.zeros(2)

    # A4 measures left–right, top–bottom and diagonal lighting differences.
    tl, tr, bl, br = means
    spatial = np.array([tl + bl - tr - br, tl + tr - bl - br, tl + br - tr - bl])
    total_y = means.sum()
    spatial = spatial / total_y if abs(total_y) > EPS else np.zeros(3)

    # A5 measures horizontal and vertical changes after standardizing each corner.
    z = (y - means[:, None, None]) / np.maximum(stds[:, None, None], EPS)
    horizontal = np.mean(np.diff(z, axis=2) ** 2)
    vertical = np.mean(np.diff(z, axis=1) ** 2)

    features = dict(A1=np.array([means.mean()]), A2=np.array([stds.mean()]),
                    A3=color, A4=spatial, A5=np.array([horizontal, vertical]))
    features["combined"] = np.concatenate(list(features.values()))
    # Each corner contributes three RGB means followed by three standard deviations.
    features["baseline"] = np.column_stack([rgb_means, corners.std(axis=(1, 2))]).ravel()
    return features
