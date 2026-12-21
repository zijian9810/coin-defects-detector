"""Only compare runs with the same split, decision rule and preprocessing."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coin_data.dataset import read_csv, write_csv
from DINO.experiments import compare_encoders as compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [dict(image_id=f"{fold}-{label}", actual=label, fold=fold,
                          category="DIRTY" if label else "good")
                     for fold in range(5) for label in (0, 1)]
        self.make_runs("dino", "layer12")

    def make_runs(self, encoder, layer):
        base = self.root / f"{encoder}_linear_probe" / "comparison_40"
        for name in (layer, layer + "_bn", "last4", "last4_bn"):
            folder = base / name
            folder.mkdir(parents=True)
            meta = dict(epochs=40, batch_size=32, learning_rate=0.01, seed=42, momentum=0.0,
                        l2_strength=1 / 704, mode=f"fixed_{name}", preprocessing_version="masked-rgb-v1")
            (folder / "metadata.json").write_text(json.dumps(meta))
            write_csv(folder / "predictions.csv", [
                dict(r, predicted=r["actual"], logit=r["actual"]) for r in self.rows
            ])
        folder = self.root / f"{encoder}_patch_knn"
        folder.mkdir()
        (folder / "results.json").write_text(json.dumps(dict(k=4, m=3)))
        (folder / "features.json").write_text(json.dumps(dict(n_reference=4243)))
        write_csv(folder / "predictions.csv", [
            dict(r, predicted=r["actual"], anomaly_score=r["actual"], threshold=1)
            for r in reversed(self.rows)
        ])

    def test_compare_by_relative_layer_and_recompute_from_predictions(self):
        self.make_runs("ijepa", "layer32")
        with patch.object(compare, "development_rows", return_value=self.rows):
            compare.main(["--cache-dir", str(self.root), "--ijepa-cache-dir", str(self.root)])
        rows = read_csv(self.root / "encoder_comparison.csv")
        self.assertEqual([r["experiment"] for r in rows],
                         ["final", "final_bn", "last4", "last4_bn", "patch_knn"])
        self.assertTrue(all(float(r["delta_f1_pp"]) == 0 for r in rows))
        self.assertTrue(all(float(r["dino_auroc"]) == 1 for r in rows))

    def test_refuse_changed_fold_or_threshold(self):
        path = self.root / "dino_patch_knn" / "predictions.csv"
        with patch.object(compare, "development_rows", return_value=self.rows):
            original = read_csv(path)
            for field, value, message in [("fold", 0, "folds"), ("threshold", 0.5, "cutoffs")]:
                rows = [r.copy() for r in original]
                rows[0][field] = value
                write_csv(path, rows)
                with self.assertRaisesRegex(ValueError, message):
                    compare.local_results(self.root, "dino")


if __name__ == "__main__":
    unittest.main()
