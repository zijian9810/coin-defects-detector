"""Paired counts depend on image identity and verified held-out decisions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coin_data.dataset import MANIFEST, read_csv, write_csv
from evaluation.evaluation import compare, evaluate


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left = Path(tmp.name) / "ijepa"
        self.right = Path(tmp.name) / "resnet18"
        self.output = Path(tmp.name) / "paired.csv"

    def make_runs(self, **alignment):
        def scores(misses):
            return [
                dict(image_id=r["path"], actual=int(r["label"]), category=r["category"],
                     fold=int(r["fold"]), face="building", rotation_ccw_degrees=0,
                     anomaly_score=0.9 if bool(int(r["label"])) != (i in misses) else 0.1)
                for i, r in enumerate(read_csv(MANIFEST))
            ]

        left, right = scores({0, 1}), scores({1, 2, 3})
        right[0].update(alignment)
        with patch("evaluation.visualization.save_confusion_matrix"):
            evaluate(left, self.left, method="I-JEPA", k=4, m=3)
            evaluate(right[::-1], self.right, method="ResNet-18", k=4)

    def test_pair_by_id_across_different_row_orders(self):
        self.make_runs()
        result = compare(self.left, self.right, self.output)
        self.assertEqual(result[0], dict(
            group="all_images", n=880, both_correct=876, both_wrong=1,
            ijepa_only_correct=2, resnet_only_correct=1, ijepa_correct=878, resnet_correct=877,
        ))
        counts = {r["group"]: int(r["n"]) for r in read_csv(self.output)}
        self.assertEqual((counts["all_good"], counts["all_defects"]), (531, 349))
        self.assertEqual(counts["DIRTY"], 93)

    def test_wrong_fold_or_decision_is_rejected(self):
        self.make_runs()
        path = self.left / "predictions.csv"
        original = read_csv(path)
        for change in ({"threshold": "0.89"}, {"predicted": "1"}, {"fold": "8"},
                       {"image_id": original[1]["image_id"]}):
            with self.subTest(change=change):
                write_csv(path, [dict(original[0], **change), *original[1:]])
                with self.assertRaises(ValueError):
                    compare(self.left, self.right, self.output)
                self.assertFalse(self.output.exists())

    def test_inconsistent_alignment_is_rejected(self):
        self.make_runs(rotation_ccw_degrees=20)
        with self.assertRaisesRegex(ValueError, "alignment"):
            compare(self.left, self.right, self.output)


if __name__ == "__main__":
    unittest.main()
