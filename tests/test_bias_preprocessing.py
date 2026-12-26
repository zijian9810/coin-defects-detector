"""Synthetic checks for the background probes and fold-specific corrections."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from coin_data.illumination import correct_illumination, fit_reference, luminance
from coin_data.preprocess import descriptor, estimate_geometry, extract_corners, original_rgb, prepare_rgb
from experiments.utils.background_features import extract_background_features


class BiasPreprocessingTests(unittest.TestCase):
    def test_fixed_mean_preserves_the_original_image(self):
        image = np.arange(48, dtype=float).reshape(4, 4, 3)
        original = image.copy()
        corrected = correct_illumination(image, "mean", {"mean": 45.0})
        self.assertAlmostEqual(luminance(corrected).mean(), 45.0)
        np.testing.assert_array_equal(image, original)

    def test_descriptive_names_accept_existing_references(self):
        image = np.arange(48, dtype=float).reshape(4, 4, 3)
        for code, name in [("B0", None), ("B1", "mean"), ("B2", "mean_std"),
                           ("B3", "rgb"), ("B4", "histogram")]:
            with self.subTest(method=name):
                ref = fit_reference([image * 2], code)
                result = correct_illumination(image, name, ref)
                expected = image if name is None else image * 2
                np.testing.assert_allclose(luminance(result), luminance(expected), atol=1e-10)

    def test_luminance_keeps_unclipped_patch_values(self):
        corners = np.full((4, 2, 2, 3), 300.5)
        corners[0] = -1.5
        np.testing.assert_allclose(luminance(corners), corners[..., 0])

    def test_corner_order_and_features(self):
        # Each corner alternates horizontally by one unit about a distinct mean.
        levels = np.array([[2, 4], [8, 16]])
        pixels = np.kron(levels, np.ones((2, 2))) + [-1, 1, -1, 1]
        rgb = (pixels[..., None] * [1, 2, 3]).astype(np.uint8)
        corners = extract_corners(rgb, size=2)
        self.assertEqual(corners.shape, (4, 2, 2, 3))
        np.testing.assert_array_equal(corners[:, 0, 0, 0], [1, 3, 7, 15])

        features = extract_background_features(corners)
        luma = 0.299 + 2 * 0.587 + 3 * 0.114
        expected = [[7.5 * luma], [luma], [1 / 6, 1 / 3], [-10 / 30, -18 / 30, 6 / 30]]
        self.assertEqual(set(features), {"A1", "A2", "A3", "A4"})
        for i, values in enumerate(expected, 1):
            np.testing.assert_allclose(features[f"A{i}"], values, atol=1e-6)

    def test_black_corners_have_finite_features(self):
        features = extract_background_features(np.zeros((4, 4, 4, 3), dtype=np.uint8))
        for values in features.values():
            self.assertTrue(np.isfinite(values).all())

    def test_invalid_inputs_and_mismatched_references(self):
        rgb = np.ones((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            extract_corners(rgb, size=5)
        with self.assertRaises(ValueError):
            fit_reference([], "B1")
        with self.assertRaises(ValueError):
            correct_illumination(rgb, "B2", fit_reference([rgb], "B3"))
        with self.assertRaises(ValueError):
            correct_illumination(rgb, "B2", fit_reference([rgb], "B2"))
        with self.assertRaises(ValueError):
            correct_illumination(rgb[..., 0], "B0")

    def test_original_and_global_gain_keep_float_values(self):
        rgb = np.ones((4, 4, 3), dtype=np.uint8)
        rgb[0, 0] = 200
        original = correct_illumination(rgb, "B0")
        np.testing.assert_array_equal(original, rgb)
        self.assertTrue(np.issubdtype(original.dtype, np.floating))
        training = (np.full_like(rgb, level) for level in (30, 50))
        ref = fit_reference(training, "B1")
        corrected = correct_illumination(rgb, "B1", ref)
        np.testing.assert_allclose(corrected, rgb * (40 / rgb.mean()), rtol=1e-6)
        self.assertGreater(corrected.max(), 255)

    def test_luminance_and_channel_moments(self):
        rgb = np.arange(1, 49, dtype=np.uint8).reshape(4, 4, 3)
        training = (rgb * [3, 2, 1] + 5).astype(np.uint8)
        ref = fit_reference(iter([training]), "B2")
        result = correct_illumination(rgb, "B2", ref)
        y = [0.299, 0.587, 0.114]
        np.testing.assert_allclose(result @ y, training @ y, atol=1e-5)
        ref = fit_reference(iter([training]), "B3")
        np.testing.assert_allclose(correct_illumination(rgb, "B3", ref), training, atol=1e-5)

    def test_histogram_matching_preserves_brightness_order(self):
        rgb = np.full((8, 8, 3), 10, dtype=np.uint8)
        rgb[4:] = 20
        training = np.where(rgb == 10, 30, 90).astype(np.uint8)
        ref = fit_reference(iter([training]), "B4")
        result = correct_illumination(rgb, "B4", ref)
        np.testing.assert_allclose(result, training, atol=1)

    def test_background_gain_excludes_coin_and_all_test_corners(self):
        y, x = np.ogrid[:512, :512]
        coin = (x - 256) ** 2 + (y - 256) ** 2 < 230 ** 2
        corners = ((x < 32) | (x >= 480)) & ((y < 32) | (y >= 480))
        photo = np.where(coin, 150, 6).astype(np.uint8)
        geometry = estimate_geometry(np.repeat(photo[..., None], 3, axis=2))
        excluded = geometry.coin_mask | corners
        np.testing.assert_array_equal(geometry.background_mask, ~excluded)
        rgb = np.repeat(np.where(excluded, 150, 6)[..., None], 3, axis=2)
        training = np.repeat(np.where(excluded, 60, 12)[..., None], 3, axis=2)
        ref = fit_reference([training], "B5", geometries=[geometry])
        result = correct_illumination(rgb, "background", ref, geometry=geometry)
        np.testing.assert_allclose(result, 2.0 * rgb, rtol=1e-6)

    def test_quadratic_fit_ignores_coin_and_corners(self):
        axis = np.linspace(-1, 1, 256)
        x, y = np.meshgrid(axis, axis)
        surface = 9 + x - 2 * y + x * y - x**2 + 2 * y**2
        coin = x**2 + y**2 < 0.9**2
        photo = np.where(coin, 90, 8).astype(np.uint8)
        geometry = estimate_geometry(np.repeat(photo[..., None], 3, axis=2))
        background = geometry.background_mask
        training = np.where(background, 7.5, 200)
        training = np.repeat(training[..., None], 3, axis=2)
        ref = fit_reference([training], "quadratic", geometries=[geometry])
        self.assertAlmostEqual(ref["mean"], 7.5)

        # The fitted offset must extend into the excluded areas without clipping.
        rgb = np.repeat(surface[..., None], 3, axis=2)
        rgb[~background] = [0, 127, 255]
        expected = rgb + (7.5 - surface)[..., None]
        corrected = correct_illumination(rgb, "quadratic", ref, geometry=geometry)
        np.testing.assert_allclose(corrected, expected, atol=1e-10)
        self.assertLess(corrected.min(), 0)
        self.assertGreater(corrected.max(), 255)
        with self.assertRaisesRegex(ValueError, "Geometry"):
            correct_illumination(rgb[:-1], "quadratic", ref, geometry=geometry)

    def test_custom_corners_and_fractional_background(self):
        rgb = np.full((12, 12, 3), 3.25)
        rgb[:2, :2] = 200
        with patch("coin_data.preprocess.coin_circle", return_value=(6, 6, 0)):
            ref = fit_reference([rgb], "background", corner_size=2)
            self.assertAlmostEqual(ref["mean"], 3.25)
            result = correct_illumination(rgb / 2, "B5", ref)
            np.testing.assert_allclose(result, rgb)
            with self.assertRaisesRegex(ValueError, "No background"):
                _ = estimate_geometry(rgb, corner_size=6).background_mask


class CorrectedGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = Image.new("RGB", (256, 256), (14, 4, 10))
        draw = ImageDraw.Draw(cls.image)
        draw.ellipse((13, 13, 242, 242), fill=(235, 140, 80))
        draw.rectangle((92, 104, 163, 157), fill="black")
        draw.polygon([(92, 52), (167, 72), (149, 92)], fill=(90, 60, 110))
        ref, _ = descriptor(cls.image)
        cls.templates = (np.zeros_like(ref), ref)

    def test_corrected_arrays_keep_the_original_exif_orientation(self):
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                photo = self.image.copy()
                photo.getexif()[274] = orientation
                geometry = estimate_geometry(photo)
                pixels, *_ = prepare_rgb(np.asarray(photo), geometry=geometry)
                expected = original_rgb(ImageOps.exif_transpose(photo))
                np.testing.assert_array_equal(pixels, expected)

    def test_reuse_geometry_for_a_corrected_array(self):
        photo = self.image.rotate(32, Image.Resampling.BICUBIC)
        geometry = estimate_geometry(photo, self.templates)
        original, mask, *info = prepare_rgb(photo, self.templates)
        same, repeated, *metadata = prepare_rgb(np.asarray(photo), geometry=geometry)
        np.testing.assert_array_equal(same, original)
        np.testing.assert_array_equal(repeated, mask)
        self.assertEqual(metadata, info)

        # This array alone has no detectable rim. Use the geometry of the original.
        dark = np.full((256, 256, 3), [-2.0, 3.6, 258.0])
        pixels, repeated, *metadata = prepare_rgb(dark, geometry=geometry)
        np.testing.assert_array_equal(repeated, mask)
        np.testing.assert_array_equal(pixels[112, 112], [0, 4, 255])
        self.assertFalse(pixels[~mask].any())
        self.assertEqual(metadata, info)
        with self.assertRaisesRegex(ValueError, "same size"):
            prepare_rgb(dark[:-1], geometry=geometry)


if __name__ == "__main__":
    unittest.main()
