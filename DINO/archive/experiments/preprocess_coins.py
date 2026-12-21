"""Reproduce the grayscale, rotation-aligned SSL mean and difference images."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import binary_fill_holes, gaussian_filter, label, map_coordinates

ARCHIVE = Path(__file__).resolve().parents[1]
ROOT = ARCHIVE.parent.parent
VERSION = "aligned-gray-union-v1"
# Fixed references define this preprocessing method, rather than training settings.
REFERENCE_COINS = (
    ("Manufacturing_defects__good__CAM2-20260327 172711365_resized.tif", -45),
    ("Manufacturing_defects__good__CAM3-20260327 172649981_resized.tif", 90),
)
EXPECTED_MEANS_SHA256 = "89ce8ca1267dbe864b358de896054089172277701c7b3e6cfd01176b89136332"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def image_id(path):
    """Stable identity shared by original and transformed images."""
    parts = Path(path).parts
    start = next(i for i, part in enumerate(parts) if part.startswith("dataset_public_"))
    return Path(*parts[start:]).as_posix()


def descriptor(image):
    size, samples = 192, 720
    angles = np.arange(samples) * 2 * np.pi / samples
    a = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR),
                   dtype=np.float64)
    # scipy.ndimage is only partly annotated: the cast and asarray calls here and the Any
    # below only satisfy static type checkers and do not change the computation.
    components, count = cast("tuple[np.ndarray, int]",
                             label(a > max(20, float(np.percentile(a, 90)) * .26)))
    if not count:
        raise ValueError("Cannot locate a coin in an empty image")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    mask = np.asarray(binary_fill_holes(components == sizes.argmax()))
    yy, xx = np.nonzero(mask)
    cx, cy = xx.mean(), yy.mean()
    radii = np.linspace(.12, .94, 64) * np.sqrt(mask.sum() / np.pi)
    coords = np.array([cy + radii[:, None] * np.sin(angles),
                       cx + radii[:, None] * np.cos(angles)])
    polar = map_coordinates(a, coords, order=1, mode="constant")
    polar -= gaussian_filter(polar, (2, 12), mode=cast(Any, ("nearest", "wrap")))
    polar -= polar.mean(axis=1, keepdims=True)
    polar /= np.linalg.norm(polar) + 1e-12
    center = ((cx + .5) * image.width / size - .5,
              (cy + .5) * image.height / size - .5)
    return np.fft.rfft(polar, axis=1), center


def get_angle(features, reference):
    n = 720
    correlation = np.fft.irfft(np.sum(features * np.conj(reference), axis=0), n=n)
    j = int(correlation.argmax())
    before, peak, after = correlation[(j - 1) % n], correlation[j], correlation[(j + 1) % n]
    denominator = before - 2 * peak + after
    delta = .5 * (before - after) / denominator if denominator < -1e-12 else 0
    return (j + float(np.clip(delta, -.5, .5))) * 360 / n, float(peak)


def warp_gray(image, center, angle):
    """Convert to grayscale BEFORE a single bicubic rotation and translation."""
    co, si = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    cx, cy = center
    t = 255.5
    return np.asarray(image.convert("L").transform(
        (512, 512), Image.Transform.AFFINE,
        (co, -si, cx - co * t + si * t, si, co, cy - si * t - co * t),
        resample=Image.Resampling.BICUBIC, fillcolor=0))


def difference_image(aligned, mean):
    difference = aligned.astype(np.float32) - mean
    magnitude = np.abs(difference)
    # Retain the previous nonlinear scale and clipping, including above 40.
    absolute_display = np.where(
        magnitude >= 40, 255 * (1 - np.clip(magnitude ** 2 / 1000, 0, 1)), 255.)
    lighter_display = np.where(difference > 25, 0., 255.)
    # Black wherever either rule is black: minimum DISPLAY intensity.
    return np.rint(np.minimum(absolute_display, lighter_display)).astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ARCHIVE / "configs/dino_linear_probe.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "DINO/data/preprocessed")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Reconstruct private split records locally. The existing public development
    # manifest fixes membership; final test is the remaining original test pool.
    supervised = read_csv(ROOT / config["manifest"])
    development_ids = {image_id(r["path"]) for r in supervised}
    manifests = {"ssl_train": [], "supervised_5fold": supervised, "final_test": []}
    test_ids = set()
    for family, source in [("dataset_public_manufacturing_defects", "production"),
                           ("dataset_public_circulation_quality", "circulation")]:
        for split, quality in [("train", "good"), ("test", "good"), ("test", "bad")]:
            for path in sorted((args.dataset_root / family / split / quality).rglob("*.tif")):
                identity = path.relative_to(args.dataset_root).as_posix()
                category = "good" if quality == "good" else path.stem.split("__")[1]
                row = dict(path=identity, source=source, original_split=split,
                           label=int(quality == "bad"), category=category)
                if split == "train":
                    manifests["ssl_train"].append(row)
                else:
                    test_ids.add(identity)
                    if identity not in development_ids:
                        manifests["final_test"].append(row)
    if not development_ids <= test_ids:
        raise ValueError("Some development images are missing from the original test folders")
    if [len(v) for v in manifests.values()] != [4243, 880, 880]:
        raise ValueError("Expected 4243 SSL, 880 development and 880 final-test images")
    ids = [image_id(row["path"]) for rows in manifests.values() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Splits contain overlapping or duplicate images")
    ssl_ids = {r["path"] for r in manifests["ssl_train"]}
    templates = []
    for filename, angle in REFERENCE_COINS:
        identity = f"dataset_public_manufacturing_defects/train/good/{filename}"
        if identity not in ssl_ids:
            raise ValueError("Orientation references must come from the SSL split")
        with Image.open(args.dataset_root / identity) as image:
            # The historical orientation templates were rotated in RGB first.
            template = image.convert("RGB").rotate(
                angle, resample=Image.Resampling.BICUBIC)
            templates.append(descriptor(template)[0])

    def aligned_ssl(row):
        with Image.open(args.dataset_root / row["path"]) as image:
            features, center = descriptor(image)
            fits = [get_angle(features, ref) for ref in templates]
            face = int(np.argmax([fit[1] for fit in fits]))
            angle, score = fits[face]
            aligned = warp_gray(image, center, angle)
        record = dict(path=row["path"], face=["building", "number"][face],
                      rotation_ccw_degrees=angle, center_x=center[0], center_y=center[1],
                      correlation=score)
        return face, aligned, record

    sums, counts = np.zeros((2, 512, 512), dtype=np.float64), np.zeros(2, dtype=int)
    alignment = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for face, aligned, record in pool.map(aligned_ssl, manifests["ssl_train"]):
            sums[face] += aligned
            counts[face] += 1
            alignment[record["path"]] = record
    with (output / "ssl_alignment.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=list(next(iter(alignment.values()))))
        writer.writeheader()
        writer.writerows(alignment.values())
    if counts.tolist() != [2176, 2067]:
        raise ValueError("Unexpected SSL face counts")
    means = (sums / counts[:, None, None]).astype(np.float32)
    mean_path = output / "grayscale_first_face_means.npy"
    np.save(mean_path, means)
    mean_hash = hashlib.sha256(mean_path.read_bytes()).hexdigest()
    if mean_hash != EXPECTED_MEANS_SHA256:
        raise ValueError("Recomputed averages differ from the recorded experiment")
    print(f"Reproduced SSL means: {counts.tolist()}", flush=True)

    def transform(row):
        identity = image_id(row["path"])
        with Image.open(args.dataset_root / identity) as image:
            gray = image.convert("L")
            if identity in alignment:
                known = alignment[identity]
                face = ["building", "number"].index(known["face"])
                center = (float(known["center_x"]), float(known["center_y"]))
                angle, score = float(known["rotation_ccw_degrees"]), float(known["correlation"])
            else:
                features, center = descriptor(gray)
                fits = [get_angle(features, ref) for ref in templates]
                face = int(np.argmax([fit[1] for fit in fits]))
                angle, score = fits[face]
            display = difference_image(warp_gray(gray, center, angle), means[face])
        relative = Path("images") / Path(identity).with_suffix(".png")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(display).save(destination)
        return dict(row, path=relative.as_posix(), image_id=identity, face=face,
                    rotation_ccw_degrees=angle, center_x=center[0], center_y=center[1],
                    correlation=score, preprocessing_version=VERSION)

    for split, rows in manifests.items():
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            transformed = list(pool.map(transform, rows))
        with (output / f"{split}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=list(transformed[0]))
            writer.writeheader()
            writer.writerows(transformed)
        print(f"Transformed {split}: {len(rows)} images", flush=True)
    (output / "provenance.json").write_text(json.dumps({
        "version": VERSION, "means_sha256": mean_hash, "ssl_face_counts": counts.tolist(),
        "split_counts": {k: len(v) for k, v in manifests.items()},
        "final_test_used_for_training_or_evaluation": False}, indent=2) + "\n")


if __name__ == "__main__":
    main()
