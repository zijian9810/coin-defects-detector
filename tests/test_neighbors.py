"""Synthetic unit vectors exercise both detectors without loading checkpoints."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from experiments.ijepa_patch_knn import score as patch_score
from experiments.resnet18_global_knn import score as global_score
from experiments.utils.knn import cosine_knn


class CosineTests(unittest.TestCase):
    def test_distances_and_neighbor_order_match_scipy(self):
        rng = np.random.default_rng(42)
        for width in (512, 1280):
            x = rng.standard_normal((24, width)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            bank, queries = x[:17], x[17:]
            distances, indices = cosine_knn(bank, queries, k=4)
            truth = cdist(queries, bank, metric="cosine")
            np.testing.assert_array_equal(indices, np.argsort(truth, axis=1)[:, :4])
            np.testing.assert_allclose(distances, np.sort(truth, axis=1)[:, :4], atol=1e-11, rtol=0)

    def test_equal_distances_keep_earlier_reference_rows(self):
        bank = np.array([[0, 1], [1, 0], [0, -1], [0, 1]])
        distances, indices = cosine_knn(bank, np.array([[1, 0]]), k=3)
        np.testing.assert_array_equal(indices, [[1, 0, 2]])
        np.testing.assert_array_equal(distances, [[0, 1, 1]])


class NeighborTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_global_same_face_and_query_order(self):
        faces = np.array(["number", "building"] * 3)
        x = np.zeros((6, 512), dtype=np.float32)
        x[[0, 4, 5], 0] = 1
        x[[1, 2], 1] = 1
        x[3, 0] = -1
        scores = global_score(x, faces, 4, output_dir=self.out, k=2)
        np.testing.assert_allclose(scores, [0.5, 1.5])
        with np.load(self.out / "global_matches.npz") as matches:
            np.testing.assert_array_equal(matches["reference_indices"], [[0, 2], [1, 3]])
            np.testing.assert_allclose(matches["cosine_distances"], [[0, 1], [1, 2]])

    def test_patch_rim_support_and_top_three(self):
        faces = np.array(["number", "building"] + ["number"] * 4)
        x = np.zeros((6, 256, 1280), dtype=np.float32)
        x[:, :, 0] = 1
        x[[1, 5], 18, :2] = [0, 1]
        x[[1, 5], 19, 0] = -1
        x[0, 20, :2] = [0, 1]
        masks = np.zeros((6, 224, 224), dtype=bool)
        # Only one pixel per patch, at flat positions 17 through 21.
        masks[:, 27, 27:84:14] = True
        masks[0, 27, 83] = False  # Position 21 has only three same-face references.
        scores = patch_score(x, faces, 5, masks=masks, output_dir=self.out)
        np.testing.assert_allclose(scores, [(2 + 1 + 0.25) / 3])
        with np.load(self.out / "patch_matches.npz") as matches:
            heat = matches["patch_scores"][0]
            self.assertEqual(np.isfinite(heat).sum(), 4)
            np.testing.assert_allclose(heat[1, 1:5], [0, 1, 2, 0.25])
            np.testing.assert_array_equal(matches["top_patch_indices"], [[19, 18, 20]])
            np.testing.assert_array_equal(matches["reference_indices"][0, 1, 3], [0, 2, 3, 4])
            self.assertTrue((matches["reference_indices"][0, 1, 5] == -1).all())
            self.assertTrue(np.isnan(matches["cosine_distances"][0, 1, 5]).all())

    def test_insufficient_support_reports_development_rows(self):
        x = np.zeros((6, 256, 1280), dtype=np.float32)
        x[:, :, 0] = 1
        masks = np.zeros((6, 224, 224), dtype=bool)
        masks[:, 0, :42] = True
        masks[5, 0, 28:42] = False
        with self.assertRaisesRegex(ValueError, r"development rows \[1\]"):
            patch_score(x, np.array(["number"] * 6), 4, masks=masks, output_dir=self.out)
        self.assertFalse((self.out / "patch_matches.npz").exists())


if __name__ == "__main__":
    unittest.main()
