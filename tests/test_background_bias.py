"""Check that held-out photographs and labels stay out of the fitted pipeline."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from coin_data.dataset import read_csv
from coin_data.illumination import fit_reference, luminance
from coin_data.preprocess import extract_corners
from experiments import background_bias as bias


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
                    image[coin] = [80, 90 + fold, 70]
                    Image.fromarray(image).save(root / name)
                    rows.append(dict(image_id=name, source=source, fold=fold))

            folder = bias.prepare(root, rows, root / "cache", workers=1)
            measurements = read_csv(folder / "measurements.csv")
            expected = {(r["image_id"], method) for r in rows for method in bias.METHODS}
            for row in measurements:
                expected.remove((row["image_id"], row["method"]))
                rgb = bias.corrected_image(root, row, folder, row["method"])
                mean = luminance(extract_corners(rgb)).mean()
                self.assertAlmostEqual(mean, float(row["corner_mean"]))
            self.assertFalse(expected)

    def test_reference_uses_only_training_photographs(self):
        y, x = np.ogrid[:128, :128]
        coin = (x - 64) ** 2 + (y - 64) ** 2 <= 58 ** 2
        images = []
        for level in (2, 4, 16, 6, 8, 18):
            image = np.full((128, 128, 3), level, dtype=np.uint8)
            image[coin] = [80 + level, 90, 70]
            images.append(image)
        folds = np.array([0, 1, 2, 3, 4, 2])
        train = [images[i] for i in (0, 1, 3, 4)]

        for method in ("mean", "mean_std", "rgb", "histogram", "background"):
            with self.subTest(method=method):
                expected = fit_reference(train, method)
                actual = bias.fold_reference(images, folds, 2, method)
                changed = images.copy()
                changed[2] = changed[5] = images[0]
                repeated = bias.fold_reference(changed, folds, 2, method)
                for key in expected.keys() - {"method", "corner_size"}:
                    np.testing.assert_allclose(actual[key], expected[key])
                    np.testing.assert_allclose(repeated[key], expected[key])

    def test_validation_outlier_and_labels_do_not_affect_training(self):
        x = np.array([[0, 50], [2, 30], [2, 10], [1, 80],
                      [3, 20], [1000, 0], [4, 40], [1, 30]], dtype=float)
        y = np.array([0, 1, 1, 0, 1, 0, 1, 0])
        held = np.isin(np.arange(len(y)), [1, 5])
        scaler = StandardScaler().fit(x[~held])
        model = LogisticRegression(C=1, solver="lbfgs", max_iter=2000)
        model.fit(scaler.transform(x[~held]), y[~held])
        expected = model.predict_proba(scaler.transform(x[held]))[:, 1]

        np.testing.assert_allclose(bias.predict_fold(x, y, held), expected)
        y[held] = 1 - y[held]
        np.testing.assert_allclose(bias.predict_fold(x, y, held), expected)


if __name__ == "__main__":
    unittest.main()
