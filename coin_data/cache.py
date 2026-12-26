"""Cache RGB coins and masks by image size and orientation."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import PIL
import scipy
from PIL import Image

from .dataset import load_dataset, ordered_ids
from .illumination import correct_illumination
from .preprocess import (
    CORNER_RGB_VERSION, CORNER_SIZE, MASKED_RGB_VERSION, REFERENCE_COINS, build_templates, corner_rgb,
    estimate_geometry, prepare_rgb,
)

DEFAULT_CACHE = Path(".coin-cache")
ORIENTATIONS = ("aligned", "original")
RGB_PROFILES = {
    "coin": MASKED_RGB_VERSION,
    "background": "exterior-rgb-v1",
    "full": "full-frame-rgb-v1",
    "corners": CORNER_RGB_VERSION,  # Retain the earlier four-tile input for existing callers.
}


def file_info(path):
    """Identify a source without reading its contents."""
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, modified=stat.st_mtime_ns)


def cached_folder(parent, settings, build):
    """Reuse the same inputs and settings. Incomplete runs stay out of the cache."""
    parent.mkdir(parents=True, exist_ok=True)
    settings_text = json.dumps(settings, sort_keys=True, indent=2)

    def find_run():
        for path in parent.glob("run-*/settings.json"):
            if path.read_text() == settings_text:
                return path.parent

    existing = find_run()
    if existing:
        return existing

    with TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        build(folder)
        (folder / "settings.json").write_text(settings_text)
        # Reuse another experiment's result if it finished first.
        return find_run() or folder.rename(parent / f"run-{folder.name}")


@dataclass(frozen=True)
class Prepared:
    images: np.ndarray
    masks: np.ndarray
    index: list[dict]
    directory: Path


def _build(folder, ids, paths, n_reference, templates, size, workers, quadratic_targets, region):
    images = np.lib.format.open_memmap(folder / "images.npy", mode="w+", dtype="uint8",
                                       shape=(len(ids), size, size, 3))
    masks = np.lib.format.open_memmap(folder / "masks.npy", mode="w+", dtype=bool,
                                     shape=(len(ids), size, size))

    def process(i):
        with Image.open(paths[i]) as photo:
            image, geometry = photo, None
            if quadratic_targets is not None or region in ("background", "full"):
                geometry = estimate_geometry(photo, templates)
            if quadratic_targets is not None:
                target = quadratic_targets[ids[i].split("/")[0]]
                image = correct_illumination(photo.convert("RGB"), "quadratic", target, geometry=geometry)

            if region == "corners":
                # Crop before background masking. Every tile is valid for patch matching.
                images[i] = corner_rgb(image, (size, size))
                masks[i] = True
                return dict(image_id=ids[i], face=None, rotation_ccw_degrees=0.0, alignment_score=None)

            # Fit on the original exterior first. Mask before resizing to prevent pixel bleed.
            if region == "background":
                geometry = replace(geometry, coin_mask=~geometry.coin_mask)
            elif region == "full":
                geometry = replace(geometry, coin_mask=np.ones_like(geometry.coin_mask))

            pixels, mask, face, angle, score = prepare_rgb(image, templates, (size, size), geometry=geometry)
            images[i] = pixels
            masks[i] = mask
            return dict(image_id=ids[i], face=face, rotation_ccw_degrees=angle, alignment_score=score)

    try:
        # map preserves the input order even when photos finish at different times.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            index = list(pool.map(process, range(len(ids))))

        # Reject identical model inputs even if the original file formats differ.
        if n_reference:
            development = {image.tobytes() for image in images[n_reference:]}
            if any(image.tobytes() in development for image in images[:n_reference]):
                raise ValueError("Identical image in reference and development sets")
        images.flush()
        masks.flush()
    finally:
        # On Windows an exception traceback can keep temporary files locked.
        del images, masks
    (folder / "index.json").write_text(json.dumps(index, indent=2))


def prepare(root: Path, reference: list[str] | None = None, development: list[dict] | None = None,
            cache_dir=DEFAULT_CACHE, workers=5, *, orientation="aligned", size=224,
            quadratic_targets=None, region="coin") -> Prepared:
    """Prepare one RGB region. Targets are keyed by dataset folder."""
    if region not in RGB_PROFILES:
        raise ValueError(f"Unknown input region: {region}")
    if orientation not in ORIENTATIONS:
        raise ValueError("Expected orientation 'aligned' or 'original'")
    if region != "coin":
        orientation = "original"  # Retain the entire field of view without coin alignment.
    if size < 1:
        raise ValueError("Image size must be positive")
    if reference is None and development is None:
        reference, development = load_dataset(root)
    elif reference is None or development is None:
        raise ValueError("Pass reference and development together, or omit both")

    ids = ordered_ids(reference, development)
    # Custom manifests can point to photos outside the standard dataset root.
    paths = [root / name for name in reference]
    paths.extend(root / row.get("path", row["image_id"]) for row in development)
    # Keep existing aligned caches valid. Original images use no templates.
    settings = dict(profile="masked_rgb", version=2, size=size,
                    templates=REFERENCE_COINS if orientation == "aligned" else None,
                    n_reference=len(reference), inputs=[file_info(path) for path in paths],
                    pillow=PIL.__version__, numpy=np.__version__, scipy=scipy.__version__)

    if region != "coin":
        settings["profile"] = RGB_PROFILES[region]
    if region == "corners":
        settings["corner_size"] = CORNER_SIZE
    if quadratic_targets is not None:
        settings["quadratic"] = dict(version=1, targets=quadratic_targets)

    def build(folder):
        print(f"Preparing images ({orientation}, {size} px, n={len(ids)})", flush=True)
        templates = build_templates(root, reference) if orientation == "aligned" else None
        _build(folder, ids, paths, len(reference), templates, size, workers, quadratic_targets, region)

    folder = cached_folder(cache_dir / "inputs", settings, build)
    index = json.loads((folder / "index.json").read_text())
    images = np.load(folder / "images.npy", mmap_mode="r")
    masks = np.load(folder / "masks.npy", mmap_mode="r")
    if [row["image_id"] for row in index] != ids:
        raise ValueError(f"Damaged input cache in {folder}")
    return Prepared(images, masks, index, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--orientation", choices=ORIENTATIONS, default="aligned")
    parser.add_argument("--size", type=int, default=224, help="Square image width in pixels")
    args = parser.parse_args()
    prepared = prepare(args.dataset_root, cache_dir=args.cache_dir,
                       orientation=args.orientation, size=args.size)
    print(f"Prepared {len(prepared.index)} images in {prepared.directory}")
