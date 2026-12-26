"""Check both study modes using synthetic training IDs, labels and scores."""
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from coin_data.dataset import FAMILIES, MANIFEST, MANUFACTURING, development_rows, read_csv
from coin_data.preprocess import REFERENCE_COINS
from evaluation.evaluation import evaluate
from experiments.illumination_correction import MODELS, PROBES, Study, run_dir
from experiments.utils import linear_probe, model_report


class StudyModes(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "illumination_correction"
        self.templates = [f"{MANUFACTURING}/train/good/{name}" for name, _ in REFERENCE_COINS]
        self.bank = self.templates + [f"{FAMILIES[i % 2]}/train/good/{i}.tif" for i in range(4241)]
        self.dev = development_rows()
        loader = patch("experiments.illumination_correction.load_dataset", return_value=(self.bank, self.dev))
        loader.start()
        self.addCleanup(loader.stop)

    def study(self, mode="smoke", **settings):
        return Study(self.root, self.root / "cache", self.output, mode=mode, device="cpu", **settings)

    def test_full_preserves_original_split_and_paths(self):
        full = self.study("full")
        self.assertIs(full.reference, self.bank)
        self.assertIs(full.dev, self.dev)
        self.assertEqual(full.manifest, MANIFEST)
        self.assertEqual(full.output, self.output)
        self.assertEqual(full.predictions, self.root / "cache" / "illumination_correction" / "full")
        self.assertEqual(full.split_table().Total.tolist(), [176] * 5 + [880])
        self.assertFalse(self.output.exists())

    def test_smoke_strata_templates_and_reproducibility(self):
        study = self.study()
        self.assertEqual(study.predictions, study.output)
        self.assertEqual(study.output.parent, self.root / "cache" / "smoke")
        self.assertEqual(len(set(study.reference)), 64)
        self.assertTrue(set(self.templates).issubset(study.reference))
        self.assertEqual(Counter(name.split("/")[0] for name in study.reference),
                         {source: 32 for source in FAMILIES})
        groups = Counter((r["fold"], r["image_id"].split("/")[0], r["actual"]) for r in study.dev)
        self.assertEqual(len(groups), 20)
        self.assertEqual(set(groups.values()), {4})
        self.assertEqual(study.split_table().Total.tolist(), [16] * 5 + [80])
        self.assertEqual(study.dev, [r for r in self.dev if r in study.dev])
        self.assertEqual(study.dev, self.study(per_source=40).dev)
        self.assertEqual(study.reference, self.study().reference)
        changed = self.study(sample_seed=123, per_group=2)
        self.assertNotEqual(changed.reference, study.reference)
        self.assertNotEqual(changed.output, study.output)
        self.assertEqual(len(changed.dev), 40)
        self.assertFalse(self.output.exists())

    def test_manifest_is_shared_by_probe_calibration_and_reports(self):
        study = self.study()
        self.assertEqual(study.reference, [r["path"] for r in read_csv(study.output / "reference.csv")])
        self.assertEqual(development_rows(study.manifest), study.dev)
        _, ids, labels, folds, _ = linear_probe.load_manifest(study.manifest, self.root)
        self.assertEqual(ids, [r["image_id"] for r in study.dev])
        np.testing.assert_array_equal(labels, [r["actual"] for r in study.dev])
        np.testing.assert_array_equal(folds, [r["fold"] for r in study.dev])
        rows = [dict(r, anomaly_score=float(i)) for i, r in enumerate(study.dev)]
        with patch("evaluation.evaluation.save_confusion_matrix"):
            for condition in ("Original", "Quadratic"):
                result = evaluate(rows, run_dir(study.output, "resnet18", condition),
                                  method="test", manifest=study.manifest)
                self.assertEqual([f["calibration_n"] for f in result["folds"]], [64] * 5)
            with self.assertRaisesRegex(ValueError, "Missing"):
                evaluate(rows[:-1], self.output, method="test", manifest=study.manifest)
            with self.assertRaisesRegex(ValueError, "Missing"):
                evaluate(rows, self.output, method="test")
        saved = model_report.read_predictions(study.output, model="resnet18", manifest=study.manifest)
        self.assertEqual(len(saved), 160)
        with self.assertRaises(ValueError):
            model_report.read_predictions(study.output, model="resnet18")

    def test_region_outputs_are_independent(self):
        study = self.study()
        model = "resnet18"
        folders = set()
        with patch("evaluation.evaluation.save_confusion_matrix"):
            for region, value in (("coin", 0.75), ("background", 0.25), ("full", 0.5)):
                for condition in ("Original", "Quadratic"):
                    folder = run_dir(study.output, model, condition, region=region)
                    self.assertEqual(folder, study.output / model / f"{region}_{condition.lower()}")
                    folders.add(folder)
                    rows = [dict(r, anomaly_score=value) for r in study.dev]
                    evaluate(rows, folder, method="test", manifest=study.manifest)
        self.assertEqual(len(folders), 6)
        for region, value in (("coin", 0.75), ("background", 0.25), ("full", 0.5)):
            data = model_report.read_predictions(study.output, model=model, region=region,
                                                 manifest=study.manifest)
            self.assertTrue((data.score == value).all())
        with self.assertRaisesRegex(ValueError, "region"):
            run_dir(study.output, model, "Original", region="corners")
        table = model_report.region_table(study.output, model, manifest=study.manifest)
        self.assertEqual(len(table), 18)
        self.assertTrue((study.output / f"{model}_region_metrics.csv").is_file())

    def test_four_probes_share_features_and_select_the_right_blocks(self):
        study = self.study()
        ids = [r["image_id"] for r in study.dev]
        labels = np.array([r["actual"] for r in study.dev])
        folds = np.array([r["fold"] for r in study.dev])
        blocks = np.arange(len(ids) * 4 * 3).reshape(len(ids), 4, 3)
        cache = study.cache / "probes"
        cases = [("dino_final", False, False), ("dino_final_bn", False, True),
                 ("dino_last4", True, False), ("dino_linear", True, True)]

        def load(*args, quadratic_targets, region):
            self.assertEqual(region, "background")
            offset = 0 if quadratic_targets is None else quadratic_targets["offset"]
            return (None, ids, labels, folds, blocks + offset), {}

        with patch("experiments.illumination_correction._targets",
                   side_effect=[{"offset": k} for k in range(5)]) as target, \
             patch("experiments.dino_linear_probe.load_probe_data", side_effect=load), \
             patch.object(linear_probe, "out_of_fold_logits", return_value=labels) as predict:
            for key, last_four, bn in cases:
                x = blocks.reshape(len(ids), -1) if last_four else blocks[:, -1, :]
                for corrected in (False, True):
                    study._probe(corrected, "background", cache, **PROBES[key])
                    expected = np.stack([x + k for k in range(5)]) if corrected else x
                    np.testing.assert_array_equal(predict.call_args.args[0], expected)
                    self.assertEqual(predict.call_args.kwargs["batch_norm"], bn)
        self.assertEqual(target.call_count, 5)
        for k, call in enumerate(target.call_args_list):
            self.assertEqual(call.args[1], [name for name, fold in zip(ids, folds) if fold != k])

    def test_existing_coin_baseline_is_read_without_training(self):
        study = self.study(mode="full")
        model = "dino_final_bn"
        rows = [dict(r, logit=2 * r["actual"] - 1) for r in study.dev]
        path = run_dir(study.predictions, model, "Original")
        with patch.object(study, "run") as fit:
            study.original_coin_probe(model)
            fit.assert_called_once_with(model, "Original", region="coin")
        with patch("evaluation.evaluation.save_confusion_matrix"):
            evaluate(rows, path, method=MODELS[model], protocol="logit", metadata={"condition": "Original"})
        with patch.object(study, "run", side_effect=AssertionError):
            self.assertEqual(study.original_coin_probe(model).loc["Original", "auroc"], 1)
            study.dev[0] = dict(study.dev[0], fold=(study.dev[0]["fold"] + 1) % 5)
            with self.assertRaisesRegex(ValueError, "do not match"):
                study.original_coin_probe(model)

    def test_probe_table_pairs_the_correct_regions_and_conditions(self):
        for k, key in enumerate(PROBES):
            rows = [dict(source="Combined", region=region, condition=condition,
                         auroc=k / 10 + i / 100, mean_fold_auroc=0.6 + i / 100)
                    for region in ("Background", "Full image", "Coin only")
                    for i, condition in enumerate(("Original", "Quadratic"))]
            pd.DataFrame(rows[::-1]).to_csv(self.root / f"{key}_region_metrics.csv", index=False)
        table = model_report.probe_comparison(self.root)
        self.assertEqual(table.shape, (12, 4))
        self.assertEqual(table.loc[("DINO Last 4", "Full image")].tolist(), [20, 21, 60, 61])

    def test_figures_include_every_model_and_condition(self):
        data = pd.DataFrame([dict(model=m, condition=c, actual=y, score=y, predicted=y)
                             for m in MODELS.values() for c in ("Original", "Quadratic") for y in (0, 1)])
        curves = model_report.roc_curves(data)
        matrices = model_report.confusion_matrices(data)
        self.assertEqual({ax.get_title() for ax in curves.axes}, set(MODELS.values()))
        expected = {f"{m}\n{c}" for m in MODELS.values() for c in ("Original", "Quadratic")}
        self.assertEqual({ax.get_title() for ax in matrices.axes}, expected)

    def test_reject_invalid_modes_or_sample_sizes(self):
        with self.assertRaises(ValueError):
            self.study("smok")
        with self.assertRaises(ValueError):
            self.study(per_source=8)
        with self.assertRaises(ValueError):
            self.study(per_group=0)
        with self.assertRaises(ValueError):
            self.study(per_group=100)


if __name__ == "__main__":
    unittest.main()
