"""Synthetic score checks. No images, model weights or private score files needed."""

import csv
import json
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from coin_data.dataset import MANIFEST
from evaluation.calibration import fit_fold_thresholds, fit_threshold
from evaluation.evaluation import evaluate, save_confusion_matrix
from experiments.patchcore import report_validation
from experiments.utils.knn import replay, report_scores
from experiments.utils.reporting import save_report


class CalibrationTests(unittest.TestCase):
    def test_higher_threshold_wins_equal_f1(self):
        # 1/1 precision with 1/2 recall and 2/4 precision with 2/2 recall both give F1=2/3.
        self.assertEqual(fit_threshold([1, 0, 0, 1], [0.9, 0.8, 0.7, 0.6]), 0.9)

    def test_equal_scores_stay_together(self):
        # A positive tied with a negative cannot be accepted by itself.
        self.assertEqual(fit_threshold([1, 0, 1, 0], [0.9, 0.9, 0.6, 0.1]), 0.6)

    def test_matches_exhaustive_integer_counts(self):
        rng = np.random.default_rng(42)
        for _ in range(20):
            scores = rng.integers(0, 12, size=64)
            labels = rng.integers(0, 2, size=64)

            def exact_f1(t):
                selected = scores >= t
                return Fraction(2 * int(labels[selected].sum()), int(labels.sum() + selected.sum()))

            best = max(set(scores), key=lambda t: (exact_f1(t), t))
            self.assertEqual(fit_threshold(labels, scores), best)

    def test_holdout_cannot_change_its_own_threshold(self):
        folds = np.repeat(np.arange(5), 2)
        scores = np.tile([0.1, 0.8], 5)
        labels = np.tile([0, 1], 5)
        before = fit_fold_thresholds(labels, scores, folds)
        decisions = (scores >= before).astype(int)
        np.testing.assert_array_equal(decisions, labels)  # Equality at 0.8 counts as defective.
        scores[folds == 0] = [0.1, 0.3]
        after = fit_fold_thresholds(labels, scores, folds)
        np.testing.assert_array_equal(before[:2], after[:2])
        self.assertTrue((after[2:] == 0.3).all())
        labels[folds == 0] = [1, 0]
        relabeled = fit_fold_thresholds(labels, scores, folds)
        np.testing.assert_array_equal(before[:2], relabeled[:2])


class SharedEvaluationTests(unittest.TestCase):
    def test_classifier_predictions_need_no_calibration(self):
        result = evaluate([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.6, 0.9, 0.8])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["f1"], 0.8)
        self.assertEqual(result["auroc"], 1.0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix.png"
            save_confusion_matrix(result, path)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))

    def test_changing_decisions_changes_f1_but_preserves_ranking(self):
        scores = [-2.5, 0.4, 0.5]
        first = evaluate([0, 0, 1], [0, 0, 1], scores)
        second = evaluate([0, 0, 1], [0, 1, 1], scores)
        self.assertEqual(first["f1"], 1)
        self.assertAlmostEqual(second["f1"], 2 / 3)
        self.assertEqual(first["auroc"], second["auroc"])
        self.assertNotIn("threshold", first)
        self.assertNotIn("folds", first)

    def test_single_class_keeps_both_axes(self):
        stats = evaluate([0, 0], [1, 0], [0.7, 0.1])
        self.assertEqual(stats["confusion_matrix"], [[1, 1], [0, 0]])
        self.assertIsNone(stats["auroc"])
        self.assertIsNone(stats["recall"])

    def test_invalid_arrays_are_rejected(self):
        for args in [([], [], []), ([1], [1, 0], [1]), ([0], [0], []),
                     ([1], [2], [0.1]), ([-1], [0], [0.1]), ([1], [0], [np.nan])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                evaluate(*args)


class ExperimentReportTests(unittest.TestCase):
    def test_detector_needs_only_labels_scores_and_folds(self):
        scores = [0.1, 0.4, 0.2, 0.8, 0.3, 0.7, 0.5, 0.9, 0.2, 0.6]
        rows = [dict(actual=i % 2, fold=i // 2, anomaly_score=s) for i, s in enumerate(scores)]
        with TemporaryDirectory() as tmp:
            result = report_scores(rows, tmp, method="Example detector")
            self.assertNotIn("k", result)
            self.assertNotIn("m", result)
            self.assertEqual(result["final_threshold"], 0.4)
            self.assertEqual(result["folds"][0]["threshold"], 0.6)
            self.assertEqual(result["f1"], 0.8)
            self.assertAlmostEqual(result["auroc"], 0.96)
            self.assertEqual(result["confusion_matrix"], [[4, 1], [1, 4]])
            self.assertFalse((Path(tmp) / "breakdowns.csv").exists())

    def test_report_keeps_a_classifiers_decisions_and_uses_scores_for_auroc(self):
        rows = [
            dict(actual=0, predicted=0, confidence=0.6),
            dict(actual=1, predicted=0, confidence=0.7),
            dict(actual=1, predicted=1, confidence=0.9),
        ]
        with TemporaryDirectory() as tmp:
            result = save_report(rows, tmp, method="Example classifier", score_column="confidence")
            self.assertEqual(result["confusion_matrix"], [[1, 0], [1, 1]])
            self.assertAlmostEqual(result["f1"], 2 / 3)
            self.assertEqual(result["auroc"], 1.0)
            self.assertNotIn("threshold", result)
            self.assertFalse(result["cross_validation"])
            self.assertFalse((Path(tmp) / "scores.csv").exists())

    def test_custom_score_column_round_trips(self):
        rows = [dict(actual=i % 2, fold=i // 2, distance=i % 2) for i in range(10)]
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            settings = dict(method="Example detector", score_column="distance")
            original = report_scores(rows, tmp, **settings)
            rerun = replay(Path(tmp) / "scores.csv", Path(tmp) / "replay", **settings)
            self.assertEqual(original["decision_rule"], "distance >= threshold")
            self.assertEqual(original, rerun)


class PatchCoreTests(unittest.TestCase):
    def run_validation(self, threshold=None):
        rows = [
            dict(image_id=str(i), category="DIRTY" if y else "good", actual=y, anomaly_score=s)
            for i, (y, s) in enumerate([(1, 0.9), (0, 0.8), (0, 0.7), (1, 0.6)])
        ]
        with TemporaryDirectory() as tmp:
            result = report_validation(rows, Path(tmp), threshold=threshold)
            self.assertFalse((Path(tmp) / "fold_metrics.csv").exists())
            return result

    def test_lower_threshold_wins_equal_validation_f1(self):
        # Both 0.6 and 0.9 achieve 2/3 on all four images.
        result = self.run_validation()
        self.assertEqual(result["threshold"], 0.6)
        self.assertEqual(result["confusion_matrix"], [[0, 2], [0, 2]])
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_explicit_threshold_is_inclusive(self):
        result = self.run_validation(threshold=0.8)
        self.assertEqual(result["threshold"], 0.8)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with MANIFEST.open(encoding="utf-8-sig", newline="") as stream:
            cls.rows = [
                dict(image_id=r["path"], actual=int(r["label"]), category=r["category"],
                     fold=int(r["fold"]), face="building", rotation_ccw_degrees=0,
                     anomaly_score=0.1 if r["label"] == "0" else 0.4 if r["fold"] == "0" else 0.8)
                for r in csv.DictReader(stream)
            ]

    def test_report_uses_held_out_predictions_and_keeps_extra_columns(self):
        rows = [dict(r, scored_patches=190) for r in reversed(self.rows)]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = report_scores(rows, out, method="Synthetic patch kNN", metadata={"k": 4, "m": 3})
            self.assertEqual(result["m"], 3)
            self.assertEqual(result["final_threshold"], 0.4)
            self.assertEqual(result["folds"][0]["threshold"], 0.8)
            self.assertEqual(result["confusion_matrix"], [[531, 0], [70, 279]])
            self.assertEqual(result["f1"], 558 / 628)
            self.assertEqual(json.loads((out / "results.json").read_text()), result)
            self.assertTrue((out / "confusion_matrix.png").read_bytes().startswith(b"\x89PNG"))
            with (out / "predictions.csv").open(newline="") as stream:
                predictions = list(csv.DictReader(stream))
            self.assertEqual(len(predictions), 880)
            self.assertEqual(predictions[0]["scored_patches"], "190")
            self.assertTrue(predictions[0]["image_id"].startswith("dataset_public_"))
            self.assertTrue(all(p["predicted"] == "0" for p in predictions if p["fold"] == "0"))

    def test_bad_inputs_are_rejected_before_writing(self):
        row = self.rows[0]
        for change in (
            {"image_id": self.rows[1]["image_id"]},
            {"actual": 1 - row["actual"]}, {"category": "wrong"},
            {"fold": (row["fold"] + 1) % 5}, {"anomaly_score": np.nan},
        ):
            with self.subTest(change=change), TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    report_scores([dict(row, **change), *self.rows[1:]], tmp, method="Test")
                self.assertFalse(list(Path(tmp).iterdir()))


if __name__ == "__main__":
    unittest.main()
