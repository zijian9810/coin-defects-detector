"""Locate coin and background regions, then prepare masked RGB inputs for the encoders."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_fill_holes, gaussian_filter, label, map_coordinates

from .dataset import MANUFACTURING

IMAGE_SIZE = (224, 224)
CORNER_SIZE = 32
MASKED_RGB_VERSION = "masked-rgb-v1"
CORNER_RGB_VERSION = "corner-rgb-v1"
FACES = ("building", "number")
REFERENCE_COINS = (
    ("Manufacturing_defects__good__CAM2-20260327 172711365_resized.tif", -45),
    ("Manufacturing_defects__good__CAM3-20260327 172649981_resized.tif", 90),
)


@dataclass(frozen=True)
class Geometry:
    """Measure the rim and optional alignment once on the original photograph."""
    coin_mask: np.ndarray
    rim_center: tuple[float, float]
    radius: float
    corner_size: int = CORNER_SIZE
    face: str | None = None
    rotation_center: tuple[float, float] | None = None
    angle: float = 0.0
    alignment_score: float | None = None
    exif_orientation: int = 1

    @cached_property
    def background_mask(self):
        """Keep only exterior pixels outside the four measurement corners."""
        mask = ~self.coin_mask
        for corner in _corner_views(mask, self.corner_size):
            corner[:] = False
        if not mask.any():
            raise ValueError("No background pixels remain outside the coin and four corners")
        return mask


def estimate_geometry(image, templates=None, *, corner_size=CORNER_SIZE):
    """Use original pixel coordinates for both illumination and encoder inputs."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    orientation = image.getexif().get(274, 1) if templates is None else 1

    # The unaligned encoder fits the rim in display orientation. Map its center
    # back to the raw pixels so correction and masking share one coordinate system.
    cx, cy, radius = coin_circle(rgb if orientation == 1 else ImageOps.exif_transpose(rgb))
    if orientation in (5, 6, 7, 8):
        cx, cy = cy, cx
    if orientation in (2, 3, 7, 8):
        cx = rgb.width - 1 - cx
    if orientation in (3, 4, 6, 7):
        cy = rgb.height - 1 - cy
    y, x = np.ogrid[:rgb.height, :rgb.width]
    mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2

    if templates is None:
        return Geometry(mask, (cx, cy), radius, corner_size, exif_orientation=orientation)

    # Alignment follows the centroid of the bright region.
    face, center, angle, score = estimate_alignment(rgb, templates)
    return Geometry(mask, (cx, cy), radius, corner_size, face=FACES[face],
                    rotation_center=center, angle=angle, alignment_score=score)


def original_rgb(image, size=IMAGE_SIZE):
    """Keep the photograph's EXIF orientation and blacken the background."""
    pixels, *_ = prepare_rgb(image, templates=None, size=size)
    return Image.fromarray(pixels)


def prepare_rgb(image, templates=None, size=IMAGE_SIZE, *, geometry=None):
    """Use the original preprocessing path unless a correction supplies its own geometry."""
    if geometry is not None or not isinstance(image, Image.Image):
        if geometry is None:
            geometry = estimate_geometry(image, templates)
        return _prepare_with_geometry(image, geometry, size)

    if templates is None:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        pixels, mask = _masked_rgb(rgb, size)
        return pixels, mask, None, 0.0, None

    rgb = image.convert("RGB")
    face, center, angle, score = estimate_alignment(rgb, templates)
    pixels, support = _masked_rgb(rgb, size, center, angle)
    return pixels, support, FACES[face], angle, score


def _masked_rgb(rgb, size, center=None, angle=0, *, mask=None):
    if mask is None:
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


def _prepare_with_geometry(image, geometry, size):
    """Round a corrected image once and keep the rim and angle of the original."""
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
    else:
        # Keep corrections in floating point until preparing the encoder input.
        rgb = Image.fromarray(np.clip(np.rint(image), 0, 255).astype(np.uint8))

    mask = Image.fromarray(geometry.coin_mask)
    if rgb.size != mask.size:
        raise ValueError("Image and geometry must have the same size")
    if geometry.exif_orientation != 1:
        # Corrected arrays have no EXIF. Recover the original display orientation.
        for layer in (rgb, mask):
            layer.getexif()[274] = geometry.exif_orientation
            ImageOps.exif_transpose(layer, in_place=True)

    center, angle = geometry.rotation_center, geometry.angle

    pixels, support = _masked_rgb(rgb, size, center, angle, mask=mask)
    return pixels, support, geometry.face, angle, geometry.alignment_score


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


def corner_rgb(image, size=IMAGE_SIZE):
    """Resize the four original corners separately and keep their spatial order."""
    width, height = size
    if min(size) < 2 or width % 2 or height % 2:
        raise ValueError("Corner inputs need positive even dimensions")
    rgb = image.convert("RGB") if isinstance(image, Image.Image) else image
    corners = np.clip(np.rint(extract_corners(rgb)), 0, 255).astype(np.uint8)
    tile_size = (width // 2, height // 2)
    tiles = [np.asarray(Image.fromarray(c).resize(tile_size, Image.Resampling.BILINEAR))
             for c in corners]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
