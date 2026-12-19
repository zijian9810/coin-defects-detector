"""Cache aligned 224 px RGB coins and masks in dataset order."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import PIL
import scipy
from PIL import Image

from .dataset import load_dataset, ordered_ids
from .preprocess import REFERENCE_COINS, build_templates, prepare_rgb

DEFAULT_CACHE = Path(".coin-cache")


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


def _build(folder, root, ids, reference, workers):
    templates = build_templates(root, reference)
    images = np.lib.format.open_memmap(folder / "images.npy", mode="w+", dtype="uint8",
                                       shape=(len(ids), 224, 224, 3))
    masks = np.lib.format.open_memmap(folder / "masks.npy", mode="w+", dtype=bool,
                                     shape=(len(ids), 224, 224))

    def process(i):
        with Image.open(root / ids[i]) as photo:
            pixels, mask, face, angle, confidence = prepare_rgb(photo, templates)
        images[i] = pixels
        masks[i] = mask
        return dict(image_id=ids[i], face=face, rotation_ccw_degrees=angle,
                    alignment_score=confidence)

    # map preserves the input order even when photos finish at different times.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        index = list(pool.map(process, range(len(ids))))

    # Reject identical model inputs even if the original file formats differ.
    n = len(reference)
    development = {image.tobytes() for image in images[n:]}
    if any(image.tobytes() in development for image in images[:n]):
        raise ValueError("Identical image in reference and development sets")
    images.flush()
    masks.flush()
    (folder / "index.json").write_text(json.dumps(index, indent=2))


def prepare(root: Path, reference: list[str], development: list[dict],
            cache_dir=DEFAULT_CACHE, workers=5) -> Prepared:
    """Changing labels or folds alone does not change the prepared pixels."""
    ids = ordered_ids(reference, development)
    settings = dict(profile="masked_rgb", version=2, size=224, templates=REFERENCE_COINS,
                    n_reference=len(reference), inputs=[file_info(root / name) for name in ids],
                    pillow=PIL.__version__, numpy=np.__version__, scipy=scipy.__version__)
    def build(folder):
        print(f"Aligning {len(ids)} coins", flush=True)
        _build(folder, root, ids, reference, workers)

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
    args = parser.parse_args()
    reference, development = load_dataset(args.dataset_root)
    prepared = prepare(args.dataset_root, reference, development, args.cache_dir)
    print(f"Prepared {len(prepared.index)} images in {prepared.directory}")
