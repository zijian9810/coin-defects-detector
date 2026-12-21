"""Check the DINO notebook exports against synthetic held-out predictions."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coin_data.dataset import read_csv, write_csv
from experiments.utils import dino_report as report


class DinoReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [dict(image_id=f"{fold}-{label}", actual=label, fold=fold,
                          category="DIRTY" if label else "good")
                     for fold in range(5) for label in (0, 1)]
        folders = report.run_folders(self.root)
        for key, folder in folders.items():
            folder.mkdir(parents=True)
            write_csv(folder / "fold_metrics.csv", [
                dict(held_out_fold=i, n=2) for i in range(5)
            ])
            if key == "patch_knn":
                continue
            name = folder.name
            meta = dict(epochs=40, batch_size=32, learning_rate=0.01, seed=42, momentum=0.0,
                        l2_strength=1 / 704, mode=f"fixed_{name}", preprocessing_version="masked-rgb-v1")
            (folder / "metadata.json").write_text(json.dumps(meta))
            write_csv(folder / "predictions.csv", [
                dict(r, predicted=r["actual"], logit=r["actual"]) for r in self.rows
            ])
        folder = folders["patch_knn"]
        (folder / "results.json").write_text(json.dumps(dict(k=4, m=3)))
        (folder / "features.json").write_text(json.dumps(dict(n_reference=4243)))
        write_csv(folder / "predictions.csv", [
            dict(r, predicted=r["actual"], anomaly_score=r["actual"], threshold=1)
            for r in reversed(self.rows)
        ])

    def test_export_dino_metrics_without_external_results(self):
        output = self.root / "results"
        with patch.object(report, "development_rows", return_value=self.rows):
            report.save_metrics(self.root, output)
        rows = read_csv(output / "pooled_metrics.csv")
        self.assertEqual([r["experiment"] for r in rows],
                         ["final", "final_bn", "last4", "last4_bn", "patch_knn"])
        self.assertTrue(all(float(r["auroc"]) == float(r["f1"]) == 1 for r in rows))
        self.assertTrue(all(int(r["tn"]) == int(r["tp"]) == 5 for r in rows))
        self.assertEqual(len(read_csv(output / "fold_metrics.csv")), 25)
        self.assertEqual({p.name for p in output.iterdir()}, {"pooled_metrics.csv", "fold_metrics.csv"})

    def test_refuse_changed_fold_or_threshold(self):
        path = self.root / "dino_patch_knn" / "predictions.csv"
        with patch.object(report, "development_rows", return_value=self.rows):
            original = read_csv(path)
            for field, value, message in [("fold", 0, "folds"), ("threshold", 0.5, "cutoffs")]:
                rows = [r.copy() for r in original]
                rows[0][field] = value
                write_csv(path, rows)
                with self.assertRaisesRegex(ValueError, message):
                    report.save_metrics(self.root, self.root / "results")


if __name__ == "__main__":
    unittest.main()
