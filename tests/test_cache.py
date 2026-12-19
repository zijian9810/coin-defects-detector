"""Exercise the cache on tiny synthetic splits, including content collisions."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from coin_data.cache import cached_folder, prepare
from coin_data.dataset import FAMILIES, MANIFEST, coin_files, development_rows, image_id, read_csv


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

    def prepare(self):
        return prepare(self.root, self.reference, self.development, self.cache, workers=2)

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
