"""Paired counts depend on image identity and verified held-out decisions."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from coin_data.dataset import MANIFEST, read_csv, write_csv
from experiments.utils.knn import compare, main, report_knn, report_scores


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
        with patch("evaluation.evaluation.save_confusion_matrix"):
            report_scores(left, self.left, method="I-JEPA", metadata={"k": 4, "m": 3})
            report_scores(right[::-1], self.right, method="ResNet-18", metadata={"k": 4})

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

    def test_whole_coin_report_keeps_the_feature_index(self):
        rows = [dict(image_id=str(i), fold=i // 2, actual=i % 2, anomaly_score=0.1 + 0.8 * (i % 2))
                for i in range(10)]
        index = [{"image_id": "reference"}] + [{"image_id": r["image_id"]} for r in rows]
        prepared = SimpleNamespace(index=index, directory=Path("aligned"))
        self.right.mkdir()
        with patch("evaluation.evaluation.save_confusion_matrix"), patch("builtins.print"):
            report = report_knn(rows, prepared, {}, self.right, method="ResNet-18", k=1)
        self.assertEqual(report["k"], 1)
        self.assertNotIn("m", report)
        info = json.loads((self.right / "features.json").read_text())
        self.assertEqual(info, {"input_cache": "aligned", "n_reference": 1})
        saved = read_csv(self.right / "image_index.csv")
        self.assertEqual([row["split"] for row in saved], ["reference"] + ["development"] * 10)

    def test_replay_and_compare_commands_preserve_settings_and_predictions(self):
        self.make_runs()
        replayed = self.left.parent / "replayed"
        with patch("evaluation.evaluation.save_confusion_matrix"), patch("builtins.print"):
            main(["replay", "--scores", str(self.left / "scores.csv"), "--output-dir", str(replayed),
                  "--method", "I-JEPA", "--k", "4", "--m", "3"])
            main(["compare", "--ijepa", str(replayed), "--resnet18", str(self.right),
                  "--output", str(self.output)])
        report = json.loads((replayed / "results.json").read_text())
        self.assertEqual((report["k"], report["m"]), (4, 3))
        self.assertEqual(read_csv(replayed / "predictions.csv"), read_csv(self.left / "predictions.csv"))
        self.assertEqual(read_csv(self.output)[0]["both_correct"], "876")

    def test_replay_a_custom_score_column_without_knn_settings(self):
        scores = self.left.parent / "input.csv"
        write_csv(scores, [dict(actual=i % 2, fold=i // 2, distance=i % 2) for i in range(10)])
        with patch("evaluation.evaluation.save_confusion_matrix"), patch("builtins.print"):
            main(["replay", "--scores", str(scores), "--output-dir", str(self.left),
                  "--method", "Example", "--score-column", "distance"])
        report = json.loads((self.left / "results.json").read_text())
        self.assertNotIn("k", report)
        self.assertEqual(report["decision_rule"], "distance >= threshold")
        self.assertEqual(report["f1"], 1)
        self.assertEqual(report["folds"][0]["calibration_n"], 8)
        with self.assertRaisesRegex(ValueError, "neighbor count"):
            compare(self.left, self.right, self.output)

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
