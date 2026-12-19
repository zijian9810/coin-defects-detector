"""Encode aligned coins with I-JEPA and match patches by position and face."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import load_dataset
from evaluation.evaluation import report_knn
from experiments.utils import encoding
from experiments.utils.knn import cosine_knn, face_groups

CHECKPOINT = "IN1K-vit.h.14-300e.pth.tar"
GRID_SIZE = 16
PATCH_SIZE = 14
SHAPE = (GRID_SIZE ** 2, 1280)
KNN_METHOD = "I-JEPA patch kNN"

# Meta's source tree uses absolute imports from src.
UPSTREAM = Path(__file__).resolve().parents[1] / "vendor" / "ijepa"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))


def load(checkpoint, device):
    """Load and freeze the I-JEPA ViT-H/14 target encoder."""
    from src.models.vision_transformer import vit_huge

    payload = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    model = vit_huge(img_size=[224], patch_size=PATCH_SIZE)
    weights = {name.removeprefix("module."): value for name, value in payload["target_encoder"].items()}
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


def patch_features(prepared, checkpoint, cache_dir, device, batch_size):
    """Return 256 unit-length patch vectors per coin and their cache metadata."""
    return encoding.extract(
        prepared, checkpoint, cache_dir, device, batch_size,
        method=KNN_METHOD, shape=SHAPE, load=load, cache_version=3,
    )


def score(features, faces, n_reference, *, masks, output_dir, k=4, m=3):
    """Compare matching patches, then average each coin's m highest anomaly scores."""
    patches = SHAPE[0]
    if not 1 <= m <= patches:
        raise ValueError(f"m must be between 1 and {patches}")

    # A patch counts if even one of its 14 × 14 pixels is inside the coin.
    tiles = masks.reshape(len(faces), GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE)
    visible = tiles.any(axis=(2, 4)).reshape(len(faces), patches)
    reference, development = features[:n_reference], features[n_reference:]
    ref_visible, dev_visible = visible[:n_reference], visible[n_reference:]

    # Keep unscored patches as NaN and missing neighbor indices as -1.
    shape = (len(development), patches, k)
    distances = np.full(shape, np.nan)
    neighbors = np.full(shape, -1, dtype=np.int32)
    with threadpool_limits(limits=5, user_api="blas"):
        for refs, queries in face_groups(features, faces, n_reference, k, SHAPE):
            for position in range(patches):
                bank = refs[ref_visible[refs, position]]
                coins = queries[dev_visible[queries, position]]
                if len(bank) < k or len(coins) == 0:
                    continue

                matches, indices = cosine_knn(reference[bank, position], development[coins, position], k)
                distances[coins, position] = matches
                neighbors[coins, position] = bank[indices]

    patch_scores = distances.mean(axis=2)
    missing = np.flatnonzero(np.isfinite(patch_scores).sum(axis=1) < m)
    if len(missing):
        raise ValueError(f"Fewer than {m} valid patches for development rows {missing.tolist()}")

    # Descending score, with missing patches last and ties in patch order.
    top = np.argsort(-patch_scores, axis=1, kind="stable")[:, :m]
    scores = np.take_along_axis(patch_scores, top, axis=1).mean(axis=1)

    grid = (len(development), GRID_SIZE, GRID_SIZE)
    np.savez_compressed(
        output_dir / "patch_matches.npz",
        patch_scores=patch_scores.reshape(grid),
        reference_indices=neighbors.reshape(*grid, k),
        cosine_distances=distances.reshape(*grid, k),
        top_patch_indices=top,
    )
    return scores


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, default=Path("pretrained") / CHECKPOINT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CACHE / "ijepa_patch_knn")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--k", type=int, default=4, help="Same-face good neighbors")
    parser.add_argument("--m", type=int, default=3, help="Number of top patch scores to average")
    args = parser.parse_args(argv)
    if args.k < 1 or args.batch_size < 1:
        parser.error("k and batch size must be positive")
    if not 1 <= args.m <= 256:
        parser.error("m must be between 1 and 256")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Pass --checkpoint with the location of {CHECKPOINT}")

    reference, development = load_dataset(args.dataset_root)
    prepared = prepare(args.dataset_root, reference, development, args.cache_dir,
                       orientation="aligned", size=224)
    features, info = patch_features(
        prepared, args.checkpoint, args.cache_dir, args.device, args.batch_size,
    )
    faces = np.array([row["face"] for row in prepared.index])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores = score(
        features, faces, len(reference), masks=prepared.masks,
        output_dir=args.output_dir, k=args.k, m=args.m,
    )
    return report_knn(
        development, prepared, scores, info, args.output_dir,
        method=KNN_METHOD, k=args.k, m=args.m,
    )


if __name__ == "__main__":
    main()
