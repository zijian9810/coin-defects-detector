"""Compare each coin with good references showing the same face."""
import numpy as np
from sklearn.metrics.pairwise import cosine_distances
from threadpoolctl import threadpool_limits

from coin_data.preprocess import FACES


def face_groups(features, faces, n_reference, k, feature_shape):
    """Return row indices within each split, grouped by coin face."""
    if features.shape != (len(faces), *feature_shape):
        raise ValueError(f"Expected features of shape {feature_shape} for each coin")
    if k < 1 or not np.isin(faces, FACES).all():
        raise ValueError("Expected a positive k and a known face for every coin")

    groups = []
    for face in FACES:
        refs = np.flatnonzero(faces[:n_reference] == face)
        queries = np.flatnonzero(faces[n_reference:] == face)
        if len(queries) == 0:
            continue
        if len(refs) < k:
            raise ValueError(f"Fewer than {k} good references for {face}")
        groups.append((refs, queries))
    return groups


def cosine_knn(bank, queries, k):
    """Return each query's k smallest distances and the matching bank indices."""
    distances = cosine_distances(queries.astype(float), bank.astype(float))
    # Stable sorting gives the earlier reference priority when distances tie.
    indices = np.argsort(distances, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(distances, indices, axis=1), indices


def score_patches(features, faces, n_reference, *, grid_size, patch_size, feature_shape,
                  masks, output_dir, k=4, m=3):
    """Compare matching patches, then average each coin's m highest anomaly scores."""
    patches = grid_size ** 2
    side = grid_size * patch_size
    if masks.shape != (len(faces), side, side):
        raise ValueError(f"Expected one {side} × {side} mask for each coin")
    if not 0 < n_reference < len(faces):
        raise ValueError("Both reference and development coins are required")
    if not 1 <= m <= patches:
        raise ValueError(f"m must be between 1 and {patches}")

    # A patch counts if even one of its pixels is inside the coin.
    tiles = masks.reshape(len(faces), grid_size, patch_size, grid_size, patch_size)
    visible = tiles.any(axis=(2, 4)).reshape(len(faces), patches)
    reference, development = features[:n_reference], features[n_reference:]
    ref_visible, dev_visible = visible[:n_reference], visible[n_reference:]

    # Keep unscored patches as NaN and missing neighbor indices as -1.
    shape = (len(development), patches, k)
    distances = np.full(shape, np.nan)
    neighbors = np.full(shape, -1, dtype=np.int32)
    with threadpool_limits(limits=5, user_api="blas"):
        for refs, queries in face_groups(features, faces, n_reference, k, feature_shape):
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

    grid = (len(development), grid_size, grid_size)
    np.savez_compressed(
        output_dir / "patch_matches.npz",
        patch_scores=patch_scores.reshape(grid),
        reference_indices=neighbors.reshape(*grid, k),
        cosine_distances=distances.reshape(*grid, k),
        top_patch_indices=top,
    )
    return scores
