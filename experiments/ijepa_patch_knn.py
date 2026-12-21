"""Encode aligned coins with I-JEPA and match patches by position and face."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import load_dataset
from evaluation.evaluation import report_knn
from experiments.utils import encoding
from experiments.utils.knn import score_patches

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
    """Match the 16 × 16 grid of I-JEPA patches."""
    return score_patches(
        features, faces, n_reference, grid_size=GRID_SIZE, patch_size=PATCH_SIZE,
        feature_shape=SHAPE, masks=masks, output_dir=output_dir, k=k, m=m,
    )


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
    if not 1 <= args.m <= SHAPE[0]:
        parser.error(f"m must be between 1 and {SHAPE[0]}")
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
