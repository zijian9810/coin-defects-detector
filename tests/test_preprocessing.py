"""Small synthetic checks of the inputs shared by the coin detectors."""
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from coin_data.preprocess import (
    build_templates,
    coin_circle,
    coin_mask,
    descriptor,
    estimate_alignment,
    original_rgb,
    prepare_rgb,
)


def coin(background=(14, 4, 10)):
    image = Image.new("RGB", (256, 256), background)
    draw = ImageDraw.Draw(image)
    draw.ellipse((13, 13, 242, 242), fill=(235, 140, 80))
    # A dark patch inside the disk belongs to the coin, even if its intensity
    # is below the rim detector's threshold.
    draw.rectangle((92, 104, 163, 157), fill="black")
    draw.polygon([(92, 52), (167, 72), (149, 92)], fill=(90, 60, 110))
    return image


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = coin()
        ref, _ = descriptor(cls.image)
        cls.templates = (np.zeros_like(ref), ref)

    def test_shared_geometry_and_exterior(self):
        photo = self.image.rotate(32, Image.Resampling.BICUBIC)
        pixels, support, face, angle, quality = prepare_rgb(photo, self.templates)
        self.assertEqual(face, "number")
        self.assertAlmostEqual(angle, 328, delta=1)
        self.assertGreater(quality, 0.8)
        self.assertEqual(pixels.shape, (224, 224, 3))
        self.assertEqual(pixels.dtype, np.uint8)
        self.assertEqual(support.shape, (224, 224))
        self.assertEqual(support.dtype, bool)
        self.assertFalse(support[0, 0])
        self.assertTrue(support[112, 112])
        self.assertFalse(pixels[112, 112].any())
        self.assertFalse(pixels[~support].any())
        self.assertGreater(pixels[support].max(), 200)
        self.assertAlmostEqual(support.mean(), np.pi * 0.45**2, delta=0.02)

    def test_patchcore_input_keeps_the_exterior_black_at_128(self):
        photo = self.image.rotate(32, Image.Resampling.BICUBIC)
        _, center, angle, _ = estimate_alignment(photo, self.templates)
        mask = coin_mask(photo).rotate(angle, Image.Resampling.NEAREST, center=center)
        support = np.asarray(mask.resize((128, 128), Image.Resampling.NEAREST))
        pixels, actual_mask, face, rotation, _ = prepare_rgb(photo, self.templates, size=(128, 128))
        self.assertEqual((face, rotation), ("number", angle))
        self.assertEqual(pixels.shape, (128, 128, 3))
        np.testing.assert_array_equal(actual_mask, support)
        self.assertFalse(pixels[~support].any())
        self.assertGreater(pixels[support].max(), 200)

    def test_original_rgb_preserves_probe_orientation(self):
        photo = self.image.copy()
        photo.getexif()[274] = 6  # Display clockwise by 90 degrees.
        oriented = ImageOps.exif_transpose(photo)
        mask = coin_mask(oriented)
        support = np.asarray(mask.resize((224, 224), Image.Resampling.NEAREST))
        pixels = np.asarray(original_rgb(photo))
        self.assertFalse(pixels[~support].any())
        expected = oriented.resize((224, 224), Image.Resampling.BILINEAR)
        np.testing.assert_array_equal(pixels[50:174, 50:174], np.asarray(expected)[50:174, 50:174])

    def test_exterior_color_cannot_bleed_into_resized_coin(self):
        alternate = coin(background=(0, 5, 16))
        np.testing.assert_array_equal(original_rgb(self.image), original_rgb(alternate))

    def test_rgb_inputs_retain_color(self):
        masked, *_ = prepare_rgb(self.image, self.templates)
        patchcore, *_ = prepare_rgb(self.image, self.templates, size=(128, 128))
        for image in (original_rgb(self.image), masked, patchcore):
            pixels = np.asarray(image)
            self.assertTrue(np.any(pixels[:, :, 0] != pixels[:, :, 2]))

    def test_custom_size_keeps_pixels_and_mask_aligned(self):
        size = (192, 160)
        pixels, mask, *_ = prepare_rgb(self.image, self.templates, size=size)
        self.assertEqual(original_rgb(self.image, size=size).size, size)
        self.assertEqual(pixels.shape, (160, 192, 3))
        self.assertEqual(mask.shape, pixels.shape[:2])
        self.assertTrue(mask[80, 96])
        self.assertFalse(pixels[~mask].any())

    def test_bad_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "square"):
            coin_circle(Image.new("RGB", (224, 192)))
        with self.assertRaisesRegex(ValueError, "visible rim"):
            coin_circle(Image.new("RGB", (224, 224)))
        with self.assertRaisesRegex(ValueError, "empty image"):
            descriptor(Image.new("RGB", (224, 224)))
        with self.assertRaisesRegex(ValueError, "orientation template"):
            build_templates(Path("."), [])


if __name__ == "__main__":
    unittest.main()
