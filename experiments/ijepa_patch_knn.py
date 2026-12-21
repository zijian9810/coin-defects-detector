"""Encode aligned coins with I-JEPA and match patches by position and face."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from threadpoolctl import threadpool_limits

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import load_dataset, read_csv
from experiments.utils import encoding
from experiments.utils.knn import cosine_knn, face_groups, report_knn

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


def save_anomaly_map(run_dir, cache_dir, index, output):
    """Display one aligned coin, its patch scores and the patches used for the decision."""
    info = json.loads((run_dir / "features.json").read_text())
    rows = read_csv(run_dir / "predictions.csv")
    if not 0 <= index < len(rows):
        raise ValueError(f"Choose a development index from 0 to {len(rows) - 1}")
    row = rows[index]
    cache = cache_dir / "inputs" / info["input_cache"]
    absolute = info["n_reference"] + index
    meta = json.loads((cache / "index.json").read_text())[absolute]
    if row["image_id"] != meta["image_id"]:
        raise ValueError("Prepared images and predictions disagree")
    image = np.load(cache / "images.npy", mmap_mode="r")[absolute]
    with np.load(run_dir / "patch_matches.npz") as matches:
        heat = matches["patch_scores"][index]
        top = matches["top_patch_indices"][index]
    if (" ".join(map(str, top)) != row["top_patch_indices"] or
            not np.isclose(heat.flat[top].mean(), float(row["anomaly_score"]), atol=1e-12, rtol=0)):
        raise ValueError("Patch map and recorded score disagree")

    fig = Figure(figsize=(9.4, 5.9), layout="constrained")
    left, right = fig.subplots(1, 2)
    labels = ("good", "defective")
    actual, prediction = (labels[int(row[k])] for k in ("actual", "predicted"))
    fig.suptitle(f"Coin {index} · Fold {row['fold']}", fontsize=16, weight="bold")
    left.set_title(f"Actual {actual} · Predicted {prediction}")
    right.set_title(f"Score {float(row['anomaly_score']):.4f} · Held-out cutoff {float(row['threshold']):.4f}")
    left.imshow(image)
    cmap = colormaps["magma"].with_extremes(bad="#D8E2E4")
    im = right.imshow(heat, cmap=cmap, interpolation="nearest")
    for axis in left, right:
        axis.set_axis_off()
    for cell in top:
        y, x = np.unravel_index(cell, heat.shape)
        right.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, ec="cyan", lw=1.6, fill=False))
    fig.colorbar(im, ax=[left, right], orientation="horizontal", shrink=0.6, pad=0.04,
                 label="Mean cosine distance to good patches")
    fig.supxlabel(f"The {len(top)} outlined cells determine the score. Gray cells were excluded from matching.",
                  fontsize=10, color="#3B566A")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=155)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, default=Path("pretrained") / CHECKPOINT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CACHE / "ijepa_patch_knn")
    parser.add_argument("--heatmap", type=int, metavar="INDEX",
                        help="Draw a heatmap for a zero-based row of saved predictions without encoding")
    parser.add_argument("--heatmap-output", type=Path, help="PNG path, defaults to map_INDEX.png in --output-dir")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--k", type=int, default=4, help="Same-face good neighbors")
    parser.add_argument("--m", type=int, default=3, help="Number of top patch scores to average")
    args = parser.parse_args(argv)
    if args.heatmap_output and args.heatmap is None:
        parser.error("--heatmap-output requires --heatmap INDEX")
    if args.k < 1 or args.batch_size < 1:
        parser.error("k and batch size must be positive")
    if not 1 <= args.m <= 256:
        parser.error("m must be between 1 and 256")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.heatmap is not None:
        output = args.heatmap_output or args.output_dir / f"map_{args.heatmap}.png"
        return save_anomaly_map(args.output_dir, args.cache_dir, args.heatmap, output)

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
    rows = encoding.score_rows(development, prepared.index[len(reference):], scores)
    with np.load(args.output_dir / "patch_matches.npz") as matches:
        for row, heat, top in zip(rows, matches["patch_scores"], matches["top_patch_indices"], strict=True):
            row.update(scored_patches=int(np.isfinite(heat).sum()),
                       top_patch_indices=" ".join(map(str, top)))
    return report_knn(rows, prepared, info, args.output_dir, method=KNN_METHOD, k=args.k, m=args.m)


if __name__ == "__main__":
    main()
