"""Encode aligned coins with DINOv1 and match patches by position and face."""
import argparse
from pathlib import Path

import numpy as np

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import load_dataset
from evaluation.evaluation import report_knn
from experiments.utils import encoding
from experiments.utils.dino_features import (
    DEFAULT_CHECKPOINT, EMBED_DIM, GRID_SIZE, PATCH_SIZE, load_patch_encoder,
)
from experiments.utils.knn import score_patches

SHAPE = (GRID_SIZE ** 2, EMBED_DIM)
KNN_METHOD = "DINO patch kNN"


def patch_features(prepared, checkpoint, cache_dir, device, batch_size, *, normalization="shared"):
    """Return 196 unit-length patch vectors per coin and their cache metadata."""
    features, info = encoding.extract(
        prepared, checkpoint, cache_dir, device, batch_size,
        method=KNN_METHOD, shape=SHAPE, load=load_patch_encoder,
        normalization=encoding.NORMALIZATIONS[normalization],
    )
    info["normalization"] = normalization
    return features, info


def score(features, faces, n_reference, *, masks, output_dir, k=4, m=3):
    """Match the 14 × 14 grid of DINO patches."""
    return score_patches(
        features, faces, n_reference, grid_size=GRID_SIZE, patch_size=PATCH_SIZE,
        feature_shape=SHAPE, masks=masks, output_dir=output_dir, k=k, m=m,
    )


def report_folder(cache_dir, normalization):
    suffix = "" if normalization == "shared" else "_imagenet"
    return cache_dir / f"dino_patch_knn{suffix}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--normalization", choices=encoding.NORMALIZATIONS, default="shared",
                        help="Use mean and standard deviation 0.5 per channel (default) or ImageNet statistics.")
    parser.add_argument("--k", type=int, default=4, help="Same-face good neighbors")
    parser.add_argument("--m", type=int, default=3, help="Number of top patch scores to average")
    args = parser.parse_args(argv)
    if args.k < 1 or args.batch_size < 1:
        parser.error("k and batch size must be positive")
    if not 1 <= args.m <= SHAPE[0]:
        parser.error(f"m must be between 1 and {SHAPE[0]}")
    if args.output_dir is None:
        args.output_dir = report_folder(args.cache_dir, args.normalization)
    return args


def run(dataset_root=Path("."), checkpoint=DEFAULT_CHECKPOINT, *, cache_dir=DEFAULT_CACHE,
        device="auto", batch_size=12, normalization="shared", k=4, m=3, output_dir=None):
    """Build a good-coin bank and score the development split with cross-fitted cutoffs."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Pass --checkpoint with the location of {DEFAULT_CHECKPOINT.name}")
    if k < 1 or batch_size < 1 or not 1 <= m <= SHAPE[0]:
        raise ValueError("Expected positive k and batch size and 1 to 196 top patches")

    output_dir = output_dir or report_folder(cache_dir, normalization)
    reference, development = load_dataset(dataset_root)
    prepared = prepare(dataset_root, reference, development, cache_dir,
                       orientation="aligned", size=224)
    features, info = patch_features(
        prepared, checkpoint, cache_dir, device, batch_size, normalization=normalization,
    )
    faces = np.array([row["face"] for row in prepared.index])
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = score(
        features, faces, len(reference), masks=prepared.masks,
        output_dir=output_dir, k=k, m=m,
    )
    return report_knn(
        development, prepared, scores, info, output_dir,
        method=KNN_METHOD, k=k, m=m,
    )


def main(argv=None):
    return run(**vars(parse_args(argv)))


if __name__ == "__main__":
    main()
