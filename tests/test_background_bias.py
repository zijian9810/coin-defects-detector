"""Check that held-out photographs and labels stay out of the fitted pipeline."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from coin_data.dataset import read_csv
from coin_data.illumination import correct_illumination, fit_reference, luminance
from coin_data.preprocess import Geometry, estimate_geometry
from experiments import background_bias as bias
from experiments.utils.background_features import extract_region_features
from experiments.utils.background_report import classification_table, score_table


class BackgroundBiasTests(unittest.TestCase):
    def test_previews_and_measurements_use_the_same_held_out_target(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            y, x = np.ogrid[:224, :224]
            coin = (x - 112) ** 2 + (y - 112) ** 2 <= 101 ** 2
            for source in bias.SOURCES:
                for fold in range(5):
                    name = f"{source}-{fold}.png"
                    image = np.full((224, 224, 3), 2 + len(rows), dtype=np.uint8)
                    image[::2, :, 0] += fold + 1
                    image[coin] = [80, 90 + fold, 70]
                    Image.fromarray(image).save(root / name)
                    rows.append(dict(image_id=name, source=source, fold=fold))

            folder = bias.prepare(root, rows, root / "cache", workers=1)
            measurements = read_csv(folder / "measurements.csv")
            expected = {(r["image_id"], method) for r in rows for method in bias.METHODS}
            for row in measurements:
                expected.remove((row["image_id"], row["method"]))
                rgb = bias.corrected_image(root, row, folder, row["method"])
                mask = estimate_geometry(bias.read_image(root, row)).coin_mask
                y = luminance(rgb)
                self.assertAlmostEqual(y[~mask].mean(), float(row["background_mean"]))
                self.assertAlmostEqual(y.mean(), float(row["full_mean"]))
                self.assertAlmostEqual(y[mask].mean(), float(row["coin_mean"]))
            self.assertFalse(expected)

            for key, method in bias.PAIRS.items():
                with np.load(folder / f"circulation-0-{method}.npz") as corrected:
                    self.assertEqual(set(bias.FEATURES).intersection(corrected.files), {key})

    def test_complete_exterior_and_unpadded_disk(self):
        y, x = np.indices((12, 15))
        mask = (x - 6.4) ** 2 + (y - 5.3) ** 2 <= 4 ** 2
        geometry = Geometry(mask, (6.4, 5.3), 4, corner_size=2)
        rgb = np.stack([x + 1, 2 * y + 1, x + y + 1], axis=-1).astype(float)
        rgb[0, 0] = 200  # The complete exterior must include corner pixels.
        rgb[mask] += 70
        features = extract_region_features(rgb, geometry)
        self.assertEqual(bias.REGIONS, ("background", "full", "coin"))
        for i, inside in enumerate((~mask, np.ones_like(mask), mask)):
            values = luminance(rgb)
            parts = [values[inside & vertical & horizontal]
                     for vertical in (y < 5.3, y >= 5.3)
                     for horizontal in (x < 6.4, x >= 6.4)]
            means = np.array([part.mean() for part in parts])
            spatial = np.array([[1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
            color = rgb[inside].mean(axis=0)
            np.testing.assert_allclose(features["A1"][i], values[inside].mean())
            np.testing.assert_allclose(features["A2"][i], np.mean([part.std() for part in parts]))
            np.testing.assert_allclose(features["A3"][i], color[:2] / color.sum())
            np.testing.assert_allclose(features["A4"][i], spatial @ means / means.sum())

    def test_fold_averages_stay_separate_by_region(self):
        records = []
        for source in bias.SOURCES:
            for i, region in enumerate(bias.REGIONS):
                for key, method in bias.PAIRS.items():
                    for j, condition in enumerate(("original", method)):
                        for fold in [0, 1, 2, 3, 4, "pooled"]:
                            value = 0.5 + 0.1 * i + 0.01 * j if fold != "pooled" else 0.95
                            records.append(dict(source=source, region=region, method=condition,
                                                features=key, fold=fold, auroc=value))
        table = score_table(classification_table(records))
        self.assertEqual(table.shape, (8, 6))
        self.assertEqual(table.iloc[0].tolist(),
                         ["50.00%", "51.00%", "60.00%", "61.00%", "70.00%", "71.00%"])

    def test_reference_uses_only_training_photographs(self):
        y, x = np.ogrid[:128, :128]
        coin = (x - 64) ** 2 + (y - 64) ** 2 <= 58 ** 2
        images = []
        for level in (2, 4, 16, 6, 8, 18):
            image = np.full((128, 128, 3), level, dtype=np.uint8)
            image[::2, :, 0] += level
            image[coin] = [80 + level, 90, 70]
            images.append(image)
        folds = np.array([0, 1, 2, 3, 4, 2])
        train = [images[i] for i in (0, 1, 3, 4)]

        for method in ("mean", "mean_std", "rgb", "histogram", *bias.PAIRS.values()):
            with self.subTest(method=method):
                expected = fit_reference(train, method)
                actual = bias.fold_reference(images, folds, 2, method)
                changed = images.copy()
                changed[2] = changed[5] = images[0]
                repeated = bias.fold_reference(changed, folds, 2, method)
                for key in expected.keys() - {"method", "corner_size"}:
                    np.testing.assert_allclose(actual[key], expected[key])
                    np.testing.assert_allclose(repeated[key], expected[key])

    def test_contrast_and_color_use_exterior_pixels_only(self):
        y, x = np.ogrid[:224, :224]
        image = np.full((224, 224, 3), 8, dtype=np.uint8)
        image[(x - 112) ** 2 + (y - 112) ** 2 < 101 ** 2] = 140
        geometry = estimate_geometry(image)
        mask = geometry.background_mask
        rgb = 6 + (x % 2) * 2 + (y % 2)
        rgb = rgb[..., None] * np.array([1., 2., 3.])
        training = rgb * [2, 1, 1] + 3
        training[~mask] = 240
        for method in ("background_std", "background_color"):
            ref = fit_reference([training], method, geometries=[geometry])
            altered = rgb.copy()
            altered[~mask] = 100
            corrected = correct_illumination(rgb, method, ref, geometry=geometry)
            repeated = correct_illumination(altered, method, ref, geometry=geometry)
            np.testing.assert_allclose(repeated[mask], corrected[mask])
            if method == "background_std":
                mean = luminance(rgb[mask]).mean()
                scale = luminance(training[mask]).std() / luminance(rgb[mask]).std()
                np.testing.assert_allclose(corrected, mean + (rgb - mean) * scale)
            else:
                original = rgb[mask].mean(axis=0)
                target = training[mask].mean(axis=0)
                gain = (target / target.sum()) / (original / original.sum())
                np.testing.assert_allclose(corrected, rgb * gain)

    def test_validation_outlier_and_labels_do_not_affect_training(self):
        x = np.array([[0, 50], [2, 30], [2, 10], [1, 80],
                      [3, 20], [1000, 0], [4, 40], [1, 30]], dtype=float)
        y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
        held = np.isin(np.arange(len(y)), [1, 5])
        scaler = StandardScaler().fit(x[~held])
        model = LogisticRegression(solver="lbfgs", max_iter=2000)
        model.fit(scaler.transform(x[~held]), y[~held])
        expected = model.predict_proba(scaler.transform(x[held]))[:, 1]

        np.testing.assert_allclose(bias.predict_fold(x, y, held), expected)
        y[held] = 1 - y[held]
        np.testing.assert_allclose(bias.predict_fold(x, y, held), expected)


if __name__ == "__main__":
    unittest.main()
