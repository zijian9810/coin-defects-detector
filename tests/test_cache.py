"""Exercise the cache on tiny synthetic splits, including content collisions."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from coin_data.cache import cached_folder, prepare
from coin_data.dataset import FAMILIES, MANIFEST, coin_files, development_rows, image_id, read_csv
from coin_data.preprocess import original_rgb, prepare_rgb


class DatasetTests(unittest.TestCase):
    def test_only_original_tif_files_are_selected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("b.tif", "a.png", "a.tif", "copy.jpg"):
                (folder / name).touch()
            self.assertEqual([p.name for p in coin_files(folder)], ["a.tif", "b.tif"])

    def test_portable_ids_and_parent_traversal(self):
        name = FAMILIES[0] + "/train/good/a.tif"
        self.assertEqual(image_id("../" + name), name)
        self.assertEqual(image_id("C:\\data\\" + name.replace("/", "\\")), name)
        for path in ("unknown/a.tif", FAMILIES[1] + "/../a.tif", FAMILIES[0] + "/" + name):
            with self.assertRaises(ValueError):
                image_id(path)

    def test_valid_fold_reassignment_is_allowed(self):
        rows = read_csv(MANIFEST)
        a, b = rows[0], next(r for r in rows if r["fold"] != rows[0]["fold"])
        a["fold"], b["fold"] = b["fold"], a["fold"]
        with patch("coin_data.dataset.read_csv", return_value=rows):
            self.assertEqual(development_rows()[0]["fold"], int(a["fold"]))

    def test_development_rows_reads_a_small_manifest(self):
        name = FAMILIES[1] + "/test/bad/coin.tif"
        row = dict(path="../" + name, label="1", category="DIRTY", fold="2")
        with patch("coin_data.dataset.read_csv", return_value=[row]):
            self.assertEqual(development_rows(), [
                dict(image_id=name, actual=1, category="DIRTY", fold=2)
            ])


class CacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.reference = ["a.png"]
        self.development = [{"image_id": "b.tif"}]
        self.write("a.png", 100)
        self.write("b.tif", 140)
        templates = patch("coin_data.cache.build_templates", return_value=())
        alignment = patch("coin_data.preprocess.estimate_alignment", return_value=(0, (128, 128), 0., 1.))
        for mock in (templates, alignment):
            mock.start()
            self.addCleanup(mock.stop)

    def write(self, name, intensity):
        photo = Image.new("RGB", (256, 256))
        ImageDraw.Draw(photo).ellipse((13, 13, 242, 242), fill=(100, intensity, 130))
        photo.save(self.root / name)

    def prepare(self, **kwargs):
        return prepare(self.root, self.reference, self.development, self.cache, workers=2, **kwargs)

    def mark_reference(self):
        with Image.open(self.root / "a.png") as photo:
            marked = photo.copy()
        ImageDraw.Draw(marked).rectangle((74, 74, 94, 94), fill="black")
        marked.save(self.root / "a.png")
        return marked

    def test_original_skips_alignment_and_keeps_dark_defects(self):
        marked = self.mark_reference()
        with patch("coin_data.cache.build_templates", side_effect=AssertionError), \
             patch("coin_data.preprocess.estimate_alignment", side_effect=AssertionError):
            original = self.prepare(orientation="original")

        np.testing.assert_array_equal(original.images[0], original_rgb(marked))
        self.assertFalse(original.images[~original.masks].any())
        self.assertTrue(original.masks[0, 74, 74])
        self.assertFalse(original.images[0, 74, 74].any())
        self.assertEqual(original.index[0], dict(image_id="a.png", face=None,
                                                rotation_ccw_degrees=0.0, alignment_score=None))

    def test_each_orientation_reuses_its_own_cache(self):
        aligned = self.prepare()
        with patch("coin_data.cache.load_dataset", return_value=(self.reference, self.development)) as load:
            original = prepare(self.root, cache_dir=self.cache, orientation="original")
            load.assert_called_once_with(self.root)
        self.assertNotEqual(aligned.directory, original.directory)
        self.assertEqual(aligned.index[0]["face"], "building")
        self.assertEqual([r["image_id"] for r in original.index], ["a.png", "b.tif"])
        with patch("coin_data.cache.prepare_rgb", side_effect=AssertionError):
            self.assertEqual(self.prepare(orientation="aligned").directory, aligned.directory)
            self.assertEqual(self.prepare(orientation="original").directory, original.directory)

    def test_patchcore_size_matches_direct_preprocessing(self):
        marked = self.mark_reference()
        rotation = (0, (128, 128), 90.0, 1.0)
        with patch("coin_data.preprocess.estimate_alignment", return_value=rotation):
            default = self.prepare()
            aligned = self.prepare(orientation="aligned", size=128)
            pixels, mask, *_ = prepare_rgb(marked, templates=(), size=(128, 128))
        self.assertEqual(default.images.shape, (2, 224, 224, 3))
        self.assertNotEqual(default.directory, aligned.directory)
        np.testing.assert_array_equal(aligned.images[0], pixels)
        np.testing.assert_array_equal(aligned.masks[0], mask)

        original = self.prepare(orientation="original", size=128)
        _, mask, *_ = prepare_rgb(marked, templates=None, size=(128, 128))
        np.testing.assert_array_equal(original.images[0], original_rgb(marked, size=(128, 128)))
        np.testing.assert_array_equal(original.masks[0], mask)
        self.assertFalse(np.array_equal(aligned.images[0], original.images[0]))

    def test_probe_prepares_only_development_images(self):
        prepared = prepare(self.root, [], self.development, self.cache, orientation="original")
        self.assertEqual([row["image_id"] for row in prepared.index], ["b.tif"])
        self.assertEqual(prepared.images.shape, (1, 224, 224, 3))
        with Image.open(self.root / "b.tif") as photo:
            np.testing.assert_array_equal(prepared.images[0], original_rgb(photo))

    def test_invalid_preparation_options(self):
        with self.assertRaisesRegex(ValueError, "size"):
            self.prepare(size=0)
        with self.assertRaisesRegex(ValueError, "orientation"):
            self.prepare(orientation="unknown")
        with self.assertRaisesRegex(ValueError, "together"):
            prepare(self.root, self.reference, cache_dir=self.cache)

    def test_content_reuse_and_integrity(self):
        first = self.prepare()
        self.assertEqual([row["image_id"] for row in first.index], ["a.png", "b.tif"])
        self.assertFalse(np.any(first.images[~first.masks]))
        with patch("coin_data.cache.prepare_rgb", side_effect=AssertionError):
            self.assertEqual(self.prepare().directory, first.directory)
        self.write("b.tif", 180)
        second = self.prepare()
        self.assertNotEqual(first.directory, second.directory)
        (second.directory / "index.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.prepare()

    def test_cross_split_duplicates_fail_before_publication(self):
        self.write("b.tif", 100)  # Same pixels in a different file format.
        with self.assertRaisesRegex(ValueError, "Identical"):
            self.prepare()
        (self.root / "b.tif").write_bytes((self.root / "a.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "Identical"):
            self.prepare()
        self.assertFalse(list(self.cache.rglob("settings.json")))

    def test_concurrent_cache_publication(self):
        settings = {"size": 224}

        def build(folder):
            cached_folder(self.cache, settings, lambda other: (other / "value").write_text("first"))
            (folder / "value").write_text("second")

        complete = cached_folder(self.cache, settings, build)
        self.assertEqual((complete / "value").read_text(), "first")


if __name__ == "__main__":
    unittest.main()
