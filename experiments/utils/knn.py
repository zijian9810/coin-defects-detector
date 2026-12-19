"""Compare each coin with good references showing the same face."""
import numpy as np
from sklearn.metrics.pairwise import cosine_distances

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
