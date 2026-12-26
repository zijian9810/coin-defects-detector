"""Check region masks, retrieval and paired reports on synthetic data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from coin_data.cache import prepare
from coin_data.illumination import correct_illumination
from coin_data.preprocess import corner_rgb, estimate_geometry
from experiments.resnet18_global_knn import score
from experiments.utils.knn import score_patches
from experiments.utils.model_report import region_table


class CornerInputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_corner_order_and_independence_from_coin_pixels(self):
        photo = np.zeros((512, 512, 3), dtype=np.uint8)
        photo[:32, :32], photo[:32, -32:] = 10, 20
        photo[-32:, :32], photo[-32:, -32:] = 30, 40
        for size in (128, 224):
            original = corner_rgb(photo, (size, size))
            other = photo.copy()
            other[32:-32, 32:-32] = 255
            np.testing.assert_array_equal(original, corner_rgb(other, (size, size)))
            tile = size // 2
            expected = np.repeat(np.repeat([[10, 20], [30, 40]], tile, axis=0), tile, axis=1)
            np.testing.assert_array_equal(original[:, :, 0], expected)

    def test_correction_precedes_crop_without_alignment(self):
        y, x = np.ogrid[:512, :512]
        photo = np.full((512, 512, 3), 6, dtype=np.uint8)
        photo[(x - 256) ** 2 + (y - 256) ** 2 < 230 ** 2] = 120
        photo[:32, :32] = 15
        (self.root / "family").mkdir()
        name = "family/test.tif"
        Image.fromarray(photo).save(self.root / name)
        target = {"mean": 10.0}
        args = (self.root, [], [{"image_id": name}], self.root / "cache")
        coin = prepare(*args, orientation="original")
        with patch("coin_data.cache.build_templates", side_effect=AssertionError):
            raw = prepare(*args, region="corners")
            corrected = prepare(*args, region="corners", quadratic_targets={"family": target})
        self.assertEqual(len({data.directory for data in (coin, raw, corrected)}), 3)
        self.assertTrue(corrected.masks.all())
        self.assertIsNone(corrected.index[0]["face"])
        self.assertEqual(corrected.index[0]["rotation_ccw_degrees"], 0)
        expected = correct_illumination(photo, "quadratic", target)
        np.testing.assert_array_equal(corrected.images[0], corner_rgb(expected))
        self.assertFalse(np.array_equal(raw.images, corrected.images))
        del coin, raw, corrected

    def test_exterior_and_full_frame_share_geometry_and_preserve_corners(self):
        y, x = np.ogrid[:512, :512]
        photo = np.full((512, 512, 3), 6, dtype=np.uint8)
        photo[(x - 256) ** 2 + (y - 256) ** 2 < 230 ** 2] = 120
        photo[:32, :32] = 15
        photo[45:72, 45:72] = 18  # Outside both the coin and the old corner tiles.
        folder = self.root / "family"
        folder.mkdir()
        Image.fromarray(photo).save(folder / "test.tif")
        args = (self.root, [], [{"image_id": "family/test.tif"}], self.root / "cache")
        geometry = estimate_geometry(photo)
        directories = set()
        for target in (None, {"family": {"mean": 10.0}}):
            image = photo
            if target:
                corrected = correct_illumination(photo, "quadratic", target["family"], geometry=geometry)
                image = np.clip(np.rint(corrected), 0, 255).astype(np.uint8)
            with patch("coin_data.cache.build_templates", side_effect=AssertionError):
                for region in ("full", "background", "coin"):
                    prepared = prepare(*args, size=512, orientation="original", region=region,
                                       quadratic_targets=target)
                    directories.add(prepared.directory)
                    valid = {"full": np.ones((512, 512), bool), "background": ~geometry.coin_mask,
                             "coin": geometry.coin_mask}[region]
                    np.testing.assert_array_equal(prepared.masks[0], valid)
                    np.testing.assert_array_equal(prepared.images[0], np.where(valid[..., None], image, 0))
                    self.assertIsNone(prepared.index[0]["face"])
                    del prepared
        self.assertEqual(len(directories), 6)

    def test_background_before_downsampling_excludes_coin_colors(self):
        y, x = np.ogrid[:512, :512]
        disk = (x - 256) ** 2 + (y - 256) ** 2 < 230 ** 2
        photo = np.full((512, 512, 3), 6, dtype=np.uint8)
        photo[disk] = 120
        changed = photo.copy()
        changed[120:390, 120:390] = 240
        Image.fromarray(photo).save(self.root / "a.png")
        Image.fromarray(changed).save(self.root / "b.png")
        dev = [{"image_id": name} for name in ("a.png", "b.png")]
        for size in (128, 224):
            with patch("coin_data.cache.build_templates", side_effect=AssertionError):
                prepared = prepare(self.root, [], dev, self.root / "cache", size=size, region="background")
            np.testing.assert_array_equal(prepared.images[0], prepared.images[1])
            self.assertTrue(prepared.masks[:, 0, 0].all())
            self.assertFalse(prepared.masks[:, size // 2, size // 2].any())
            self.assertFalse(prepared.images[~prepared.masks].any())
            self.assertTrue(all(row["face"] is None for row in prepared.index))
            del prepared

    def test_both_knn_methods_use_the_entire_bank_without_face_labels(self):
        features = np.zeros((5, 512), dtype=np.float32)
        features[:, 0] = [1, -1, 1, -1, 1]
        np.testing.assert_allclose(score(features, None, 4, output_dir=self.root), [1.0])
        patches = np.repeat(features[:, None, :2], 4, axis=1)
        scores = score_patches(patches, None, 4, grid_size=2, patch_size=1, feature_shape=(4, 2),
                               masks=np.ones((5, 2, 2), bool), output_dir=self.root)
        np.testing.assert_allclose(scores, [1.0])
        with self.assertRaises(ValueError):
            score(features, None, 3, output_dir=self.root)

    def test_each_model_can_report_three_regions_independently(self):
        rows = [dict(condition=c, source=s, fold=f, actual=y, predicted=y, score=float(y))
                for c in ("Original", "Quadratic") for s in ("Circulation", "Manufacturing")
                for f in range(5) for y in (0, 1)]
        photo = pd.DataFrame(rows)
        background = photo.assign(score=0.5, predicted=0)
        (self.root / "dino_linear").mkdir()
        with patch("experiments.utils.model_report.read_predictions", side_effect=[background, photo, photo]) as read:
            table = region_table(self.root, "dino_linear")
        self.assertEqual([c.kwargs["region"] for c in read.call_args_list], ["background", "full", "coin"])
        self.assertEqual(len(table), 18)
        self.assertEqual(table.loc[("Circulation", "Coin only", "Original"), "AUROC"], 100)
        self.assertEqual(table.loc[("Manufacturing", "Background", "Quadratic"), "D_bias (pp)"], 0)


if __name__ == "__main__":
    unittest.main()
