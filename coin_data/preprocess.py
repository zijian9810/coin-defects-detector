"""Locate coin and background regions, then prepare masked RGB inputs for the encoders."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes, gaussian_filter, label, map_coordinates

from .dataset import MANUFACTURING

IMAGE_SIZE = (224, 224)
CORNER_SIZE = 32
MASKED_RGB_VERSION = "masked-rgb-v1"
FACES = ("building", "number")
REFERENCE_COINS = (
    ("Manufacturing_defects__good__CAM2-20260327 172711365_resized.tif", -45),
    ("Manufacturing_defects__good__CAM3-20260327 172649981_resized.tif", 90),
)


def original_rgb(image, size=IMAGE_SIZE):
    """Keep the photograph's EXIF orientation and blacken the background."""
    pixels, *_ = prepare_rgb(image, templates=None, size=size)
    return Image.fromarray(pixels)


def prepare_rgb(image, templates, size=IMAGE_SIZE):
    """Return RGB pixels, mask and alignment details. None keeps the original orientation."""
    if templates is None:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels, mask = _masked_rgb(rgb, size)
        return pixels, mask, None, 0.0, None

    rgb = image.convert("RGB")
    face, center, angle, score = estimate_alignment(rgb, templates)
    pixels, support = _masked_rgb(rgb, size, center, angle)
    return pixels, support, FACES[face], angle, score


def _masked_rgb(rgb, size, center=None, angle=0):
    mask = coin_mask(rgb)

    # Restore black after each interpolation so background colors cannot bleed in.
    black = Image.new("RGB", rgb.size)
    masked = Image.composite(rgb, black, mask)
    if center is not None:
        masked = masked.rotate(angle, Image.Resampling.BICUBIC, center=center)
        mask = mask.rotate(angle, Image.Resampling.NEAREST, center=center)
        masked = Image.composite(masked, black, mask)
    pixels = np.array(masked.resize(size, Image.Resampling.BILINEAR))
    support = np.asarray(mask.resize(size, Image.Resampling.NEAREST), dtype=bool)
    pixels[~support] = 0
    return pixels, support


def descriptor(image):
    """Return the coin's angular features and its center in the original image."""
    # Align using brightness. The encoder still receives the original RGB colors.
    size, samples = 192, 720
    small = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    gray = np.asarray(small, dtype=np.float64)

    # Locate the largest bright region and fill any dark marks inside it.
    regions, count = label(gray > max(20, 0.26 * np.percentile(gray, 90)))
    if not count:
        raise ValueError("Cannot locate a coin in an empty image")
    areas = np.bincount(regions.ravel())
    areas[0] = 0
    disk = binary_fill_holes(regions == areas.argmax())
    y, x = np.nonzero(disk)
    cx, cy = x.mean(), y.mean()
    center = ((cx + 0.5) * image.width / size - 0.5, (cy + 0.5) * image.height / size - 0.5)

    # Sample concentric rings so rotation becomes a shift along the angle axis.
    angles = np.arange(samples) * 2 * np.pi / samples
    radii = np.linspace(0.12, 0.94, 64)[:, None] * np.sqrt(disk.sum() / np.pi)
    rows = cy + radii * np.sin(angles)
    cols = cx + radii * np.cos(angles)
    polar = map_coordinates(gray, [rows, cols], order=1)
    polar -= gaussian_filter(polar, (2, 12), mode=("nearest", "wrap"))
    polar -= polar.mean(axis=1, keepdims=True)
    polar /= np.linalg.norm(polar) + 1e-12
    return np.fft.rfft(polar, axis=1), center


def get_angle(features, reference):
    """Find the rotation where the two ring patterns match best."""
    correlation = np.fft.irfft((features * reference.conj()).sum(axis=0))
    n = len(correlation)
    i = correlation.argmax()
    left, peak, right = correlation[i - 1], correlation[i], correlation[(i + 1) % n]
    # Estimate the peak between the two nearest sampled angles.
    curvature = left - 2 * peak + right
    offset = 0.5 * (left - right) / curvature if curvature < -1e-12 else 0
    angle = (i + np.clip(offset, -0.5, 0.5)) * 360 / n
    return float(angle), float(peak)


def build_templates(root: Path, reference: list[str]):
    """Build one orientation template per face from good training coins."""
    templates = []
    for filename, angle in REFERENCE_COINS:
        identity = f"{MANUFACTURING}/train/good/{filename}"
        if identity not in reference:
            raise ValueError(f"Missing orientation template in good training images: {identity}")
        with Image.open(root / identity) as image:
            rotated = image.convert("RGB").rotate(angle, Image.Resampling.BICUBIC)
            features, _ = descriptor(rotated)
            templates.append(features)
    return templates


def estimate_alignment(image, templates):
    """Return the best matching face index, center, rotation and confidence."""
    features, center = descriptor(image)
    matches = [get_angle(features, template) for template in templates]
    face = int(np.argmax([score for _, score in matches]))
    angle, score = matches[face]
    return face, center, angle, score


def coin_circle(image):
    """Fit the rim of a centered coin, ignoring shadows and stray highlights."""
    size = image.width
    if size != image.height:
        raise ValueError("Expected square coin photographs")

    # Scan inward along each ray for the first visible rim pixel.
    gray = np.asarray(image.convert("L"))
    origin = (size - 1) / 2
    angles = np.arange(360) * (2 * np.pi / 360)
    sin, cos = np.sin(angles), np.cos(angles)
    radii = np.arange(int(0.48 * size), int(0.42 * size), -1)
    rows = np.rint(origin + sin[:, None] * radii).astype(int)
    cols = np.rint(origin + cos[:, None] * radii).astype(int)
    hits = gray[rows, cols] > 20
    valid = hits.any(axis=1)
    if valid.sum() < 90:
        raise ValueError("Insufficient visible rim for circle fitting")
    distances = radii[hits[valid].argmax(axis=1)]
    x = distances * cos[valid]
    y = distances * sin[valid]

    # Fit a circle, discarding outliers after each pass.
    # Solve x² + y² = 2·cx·x + 2·cy·y + offset for the center (cx, cy).
    design = np.column_stack((2 * x, 2 * y, np.ones(len(x))))
    target = x * x + y * y
    keep = np.abs(distances - np.median(distances)) <= 0.012 * size
    for _ in range(3):
        if keep.sum() < 90:
            raise ValueError("Insufficient visible rim for circle fitting")
        cx, cy, offset = np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
        radius = np.sqrt(offset + cx * cx + cy * cy)
        keep = np.abs(np.hypot(x - cx, y - cy) - radius) <= 0.006 * size
    if not 0.43 * size < radius < 0.47 * size or np.hypot(cx, cy) > 0.025 * size:
        raise ValueError("Unexpected fitted coin geometry")
    return origin + cx, origin + cy, radius


def coin_mask(image):
    """Include everything inside the fitted rim, even dark defects."""
    cx, cy, radius = coin_circle(image)
    y, x = np.ogrid[:image.height, :image.width]
    return Image.fromarray((x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2)


def _corner_views(array, size):
    """Return views in top-left, top-right, bottom-left, bottom-right order."""
    if array.ndim < 2 or size < 1 or 2 * size > min(array.shape[:2]):
        raise ValueError("Expected four non-overlapping corners")
    return (array[:size, :size], array[:size, -size:],
            array[-size:, :size], array[-size:, -size:])


def extract_corners(image, size=CORNER_SIZE):
    """Stack the four corner patches at the original resolution."""
    return np.stack(_corner_views(np.asarray(image), size))


def background_mask(image, corner_size=CORNER_SIZE):
    """Select background pixels outside the fitted rim and the four measurement corners."""
    if not isinstance(image, Image.Image):
        # Only the rim fit needs 8-bit pixels. Measure brightness on the original array.
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    background = ~np.asarray(coin_mask(image), dtype=bool)
    for corner in _corner_views(background, corner_size):
        corner[:] = False
    if not background.any():
        raise ValueError("No background pixels remain outside the coin and four corners")
    return background
