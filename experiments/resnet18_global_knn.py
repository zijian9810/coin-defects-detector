"""Encode each coin with ResNet-18 and match whole images of the same face."""
import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torchvision.models import resnet18

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import load_dataset
from experiments.utils import encoding
from experiments.utils.knn import cosine_knn, face_groups, report_knn

CHECKPOINT = "resnet18_a1_0-d63eafa0.pth"
SHAPE = (512,)
KNN_METHOD = "ResNet-18 whole-coin kNN"


def load(checkpoint, device):
    """Remove the classifier so each coin produces one 512-dimensional vector."""
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.fc = nn.Identity()
    return model.eval().requires_grad_(False).to(device, memory_format=torch.channels_last)


def global_features(prepared, checkpoint, cache_dir, device, batch_size):
    """Return one unit-length vector per coin and the cache metadata."""
    return encoding.extract(
        prepared, checkpoint, cache_dir, device, batch_size,
        method=KNN_METHOD, shape=SHAPE, load=load,
    )


def score(features, faces, n_reference, *, output_dir, k=4):
    """Average the distances to the k closest good coins showing the same face."""
    reference, development = features[:n_reference], features[n_reference:]
    distances = np.empty((len(development), k))
    neighbors = np.empty((len(development), k), dtype=np.int32)
    with threadpool_limits(limits=5, user_api="blas"):
        for refs, queries in face_groups(features, faces, n_reference, k, SHAPE):
            matches, indices = cosine_knn(reference[refs], development[queries], k)
            distances[queries] = matches
            neighbors[queries] = refs[indices]

    np.savez_compressed(output_dir / "global_matches.npz",
                        reference_indices=neighbors, cosine_distances=distances)
    return distances.mean(axis=1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, default=Path("pretrained") / CHECKPOINT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CACHE / "resnet18_global_knn")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--k", type=int, default=4, help="Same-face good neighbors")
    args = parser.parse_args(argv)
    if args.k < 1 or args.batch_size < 1:
        parser.error("k and batch size must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Pass --checkpoint with the location of {CHECKPOINT}")

    reference, development = load_dataset(args.dataset_root)
    prepared = prepare(args.dataset_root, reference, development, args.cache_dir,
                       orientation="aligned", size=224)
    features, info = global_features(
        prepared, args.checkpoint, args.cache_dir, args.device, args.batch_size,
    )
    faces = np.array([row["face"] for row in prepared.index])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores = score(
        features, faces, len(reference), output_dir=args.output_dir, k=args.k,
    )
    rows = encoding.score_rows(development, prepared.index[len(reference):], scores)
    return report_knn(rows, prepared, info, args.output_dir, method=KNN_METHOD, k=args.k)


if __name__ == "__main__":
    main()
