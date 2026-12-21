"""Test DINO's patch grid and five-fold report without downloading weights."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from coin_data.cache import Prepared
from coin_data.dataset import read_csv
from DINO.experiments import dino_patch_knn as dino


class DinoPatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_defaults_and_separate_normalization_reports(self):
        args = dino.parse_args([])
        self.assertEqual((args.k, args.m, args.normalization), (4, 3, "shared"))
        self.assertEqual(args.output_dir, Path(".coin-cache/dino_patch_knn"))
        args = dino.parse_args(["--normalization", "imagenet", "--cache-dir", str(self.root)])
        self.assertEqual(args.output_dir, self.root / "dino_patch_knn_imagenet")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            dino.parse_args(["--m", "197"])

    def test_patch_grid_and_same_face_matches(self):
        faces = np.array(["building"] + ["number"] * 5)
        x = np.zeros((6, 196, 768), dtype=np.float32)
        x[:, :, 0] = 1
        x[[0, 5], 195, 0] = -1  # A perfect match on the wrong face must be ignored.
        x[5, 15, :2] = [0, 1]
        x[1, 16, :2] = [0, 1]
        masks = np.zeros((6, 224, 224), dtype=bool)
        masks[:, 31, [31, 47, 63]] = True  # Last pixel of patches 15, 16 and 17.
        masks[:, 223, 223] = True
        masks[1, 31, 63] = False  # Only three eligible references at position 17.
        scores = dino.score(x, faces, 5, masks=masks, output_dir=self.root)
        np.testing.assert_allclose(scores, [(2 + 1 + 0.25) / 3])
        with np.load(self.root / "patch_matches.npz") as matches:
            heat = matches["patch_scores"][0]
            self.assertEqual(heat.shape, (14, 14))
            self.assertEqual(np.isfinite(heat).sum(), 3)
            self.assertTrue(np.isnan(heat[1, 3]))
            np.testing.assert_array_equal(matches["top_patch_indices"], [[195, 15, 16]])
            np.testing.assert_array_equal(matches["reference_indices"][0, -1, -1], [1, 2, 3, 4])

    def test_aligned_inputs_and_held_out_thresholds(self):
        reference = [f"reference-{i}" for i in range(4)]
        development = [dict(image_id=f"coin-{i}", fold=i // 2, actual=i % 2) for i in range(10)]
        ids = reference + [r["image_id"] for r in development]
        index = [dict(image_id=name, face="number", rotation_ccw_degrees=0) for name in ids]
        masks = np.zeros((14, 224, 224), dtype=bool)
        masks[:, 0, :48] = True
        images = np.zeros((14, 224, 224, 3), dtype=np.uint8)
        images[5::2] = 255
        images[5] = 128  # Only fold 0 has a subtle defect.
        prepared = Prepared(images, masks, index, self.root)
        weights = self.root / "checkpoint.pth"
        weights.touch()

        def encoder(batch):
            # Good, subtle and obvious yield cosine distances of 0, about 1 and 2.
            signal = batch[:, :1, 0, 0]
            features = batch.new_zeros((len(batch), 196, 768))
            features[:, :, 0] = signal
            features[:, :, 1] = 1 - signal.abs()
            return features

        with patch.object(dino, "load_dataset", return_value=(reference, development)), \
             patch.object(dino, "prepare", return_value=prepared) as prepare, \
             patch.object(dino, "load_patch_encoder", return_value=encoder):
            report = dino.main(["--checkpoint", str(weights), "--device", "cpu",
                                "--cache-dir", str(self.root)])
        self.assertEqual(prepare.call_args.kwargs, dict(orientation="aligned", size=224))
        self.assertEqual(report["confusion_matrix"], [[5, 0], [1, 4]])
        self.assertAlmostEqual(report["f1"], 8 / 9)
        self.assertEqual(report["auroc"], 1)
        folder = self.root / "dino_patch_knn"
        info = json.loads((folder / "features.json").read_text())
        self.assertEqual(info["normalization"], "shared")
        rows = read_csv(folder / "predictions.csv")
        self.assertEqual([r["image_id"] for r in rows], ids[4:])
        self.assertEqual(rows[1]["top_patch_indices"], "0 1 2")
        self.assertGreater(float(rows[1]["threshold"]), float(rows[3]["threshold"]))


if __name__ == "__main__":
    unittest.main()
