"""Check experiment entry points and both encoder paths without external data or weights."""
import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torchvision.models import resnet18

from coin_data.cache import Prepared, prepare
from experiments import ijepa_patch_knn, patchcore, resnet18_global_knn
from experiments.utils.encoding import score_rows


class RunnerTests(unittest.TestCase):
    def test_patchcore_without_rotation(self):
        from PIL import Image, ImageDraw
        from coin_data.preprocess import original_rgb

        self.assertFalse(patchcore.parse_args([]).no_rotation)
        self.assertTrue(patchcore.parse_args(["--no-rotation"]).no_rotation)
        photo = Image.new("RGB", (256, 256), (8, 6, 4))
        draw = ImageDraw.Draw(photo)
        draw.ellipse((13, 13, 242, 242), fill="silver")
        draw.rectangle((65, 75, 100, 105), fill="red")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "coin.tif"
            photo.save(path)
            prepared = prepare(path.parent, [], [{"image_id": path.name}], path.parent,
                               orientation="original", size=patchcore.IMAGE_SIZE)
            batches = patchcore.patchcore_batches(torch.nn.Identity(), prepared.images, "cpu", 1)
            images, count = next(batches)

        mean, std = patchcore.encoding.IMAGENET_NORMALIZATION
        rgb = images[0].permute(1, 2, 0).numpy() * std + mean
        np.testing.assert_array_equal(np.rint(rgb * 255), original_rgb(photo, size=(128, 128)))
        self.assertEqual(count, 1)
        self.assertIsNone(prepared.index[0]["face"])
        self.assertEqual(prepared.index[0]["rotation_ccw_degrees"], 0.0)

    def test_patchcore_reports_held_out_f1(self):
        rows = [dict(fold=i, actual=y, anomaly_score=score)
                for i in range(5) for y, score in [(0, 0.1), (1, 0.5 if i == 0 else 0.9)]]
        stats = patchcore.five_fold_metrics(rows)
        self.assertAlmostEqual(stats["f1"], 8 / 9)
        self.assertEqual(stats["auroc"], 1.0)

    def test_ijepa_probe_reads_original_photographs(self):
        from coin_data.dataset import MANIFEST
        from experiments.ijepa_linear_probe import cache_metadata, load_manifest, load_probe_data

        root = Path("photos")
        _, ids, labels, folds, paths = load_manifest(MANIFEST, root)
        self.assertEqual(paths, [root / identity for identity in ids])
        self.assertTrue(all(p.suffix == ".tif" for p in paths))
        metadata = cache_metadata(ids, labels, folds)
        self.assertEqual(metadata["variant"], "original")
        self.assertEqual(metadata["preprocessing_version"], "masked-rgb-v1")
        with TemporaryDirectory() as tmp:
            cache = Path(tmp) / "old.npz"
            metadata["preprocessing_version"] = "original"
            np.savez(cache, metadata=json.dumps(metadata))
            args = SimpleNamespace(manifest=MANIFEST, dataset_root=root, feature_cache=cache,
                                   checkpoint=root / "unused")
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                load_probe_data({"device": "cpu", "encoder_batch_size": 4}, args)
            derived = Path(tmp) / "derived.csv"
            derived.write_text(MANIFEST.read_text().replace(".tif", ".png"))
            with self.assertRaisesRegex(ValueError, "original .tif"):
                load_manifest(derived, root)

    def test_probe_prepares_manifest_in_order_only_on_feature_cache_miss(self):
        from PIL import Image, ImageDraw
        from coin_data.dataset import FAMILIES, write_csv
        from coin_data.preprocess import original_rgb
        from experiments import ijepa_linear_probe as probe

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "split.csv"
            folder = root / "photos" / FAMILIES[0] / "test/good"
            folder.mkdir(parents=True)
            rows, expected = [], []
            for i in (3, 0, 2, 4, 1):
                path = folder / f"{i}.tif"
                photo = Image.new("RGB", (256, 256))
                ImageDraw.Draw(photo).ellipse((13, 13, 242, 242), fill=(100, 130, 50 + i))
                photo.save(path)
                expected.append(np.asarray(original_rgb(photo)))
                rows.append(dict(path=path.relative_to(root) if i % 2 else path, label=0,
                                 category="good", fold=i))
            write_csv(manifest, rows)
            args = SimpleNamespace(manifest=manifest, dataset_root=None, cache_dir=root / "cache",
                                   feature_cache=root / "features.npz", checkpoint=root / "unused")
            features = np.zeros((5, 4, 1280), dtype=np.float32)
            with patch.object(probe, "pooled_features", return_value=features) as encode:
                probe.load_probe_data(probe.ENCODER, args)
                np.testing.assert_array_equal(encode.call_args.args[0], expected)
            with patch.object(probe, "prepare", side_effect=AssertionError):
                data = probe.load_probe_data(probe.ENCODER, args)
                np.testing.assert_array_equal(data[-1], features)

    def test_probe_holds_out_each_fold_and_restores_image_order(self):
        from experiments.ijepa_linear_probe import out_of_fold_logits

        features = np.arange(10).reshape(10, 1)
        folds = np.array([3, 4, 0, 1, 2, 4, 0, 1, 2, 3])
        with patch("experiments.ijepa_linear_probe.fit_model", return_value=torch.nn.Identity()) as fit:
            logits = out_of_fold_logits(features, np.arange(10) % 2, folds)
        np.testing.assert_array_equal(logits, features[:, 0])
        self.assertEqual(fit.call_count, 5)
        for fold, call in enumerate(fit.call_args_list):
            np.testing.assert_array_equal(call.args[0].numpy(), features[folds != fold])

    def test_batch_norm_updates_per_training_batch_and_stops_for_validation(self):
        from experiments.ijepa_linear_probe import fit_model

        features = torch.arange(24, dtype=torch.float64).reshape(8, 3)
        labels = torch.arange(8) % 2
        model = fit_model(features, labels, batch_norm=True, learning_rate=0.01,
                          epochs=3, batch_size=4, momentum=0, l2_strength=0, seed=42)
        norm = model[0]
        self.assertEqual(norm.num_batches_tracked.item(), 6)
        self.assertFalse(norm.training)
        mean, variance = norm.running_mean.clone(), norm.running_var.clone()
        with torch.no_grad():
            model(features + 100)
        torch.testing.assert_close(norm.running_mean, mean)
        torch.testing.assert_close(norm.running_var, variance)

    def test_probe_comparison_uses_the_same_settings_for_all_four(self):
        from experiments import ijepa_linear_probe as probe

        features = np.arange(80).reshape(10, 4, 2)
        labels = np.arange(10) % 2
        folds = np.arange(10) // 2
        data = ([{"category": "example"}] * 10, list(map(str, range(10))), labels, folds, features)
        with TemporaryDirectory() as tmp, patch.object(
            probe, "out_of_fold_logits", return_value=labels * 2 - 1
        ) as fit, patch.object(probe.evaluation, "save_confusion_matrix"):
            summary = probe.compare_probes(data, Path(tmp))
            self.assertTrue((Path(tmp) / "comparison.csv").is_file())

        cases = [("32", False), ("32", True), ("29-32", False), ("29-32", True)]
        self.assertEqual([(r["blocks"], r["batch_norm"]) for r in summary], cases)
        for call, (blocks, norm) in zip(fit.call_args_list, cases, strict=True):
            expected = features[:, -1, :] if blocks == "32" else features.reshape(10, -1)
            np.testing.assert_array_equal(call.args[0], expected)
            np.testing.assert_array_equal(call.args[2], folds)
            self.assertEqual(call.kwargs, dict(batch_norm=norm, epochs=probe.EPOCHS,
                                               learning_rate=probe.LEARNING_RATE, **probe.SGD))

    def test_probe_requires_a_strictly_positive_logit(self):
        from experiments.ijepa_linear_probe import report_probe

        rows = [
            dict(image_id=str(i), category="DIRTY" if i % 2 else "good",
                 actual=i % 2, fold=i // 2, logit=logit)
            for i, logit in enumerate([0.0, 0.8] * 4 + [0.3, 0.0])
        ]
        with TemporaryDirectory() as tmp:
            stats = report_probe(rows, Path(tmp), metadata={"epochs": 40})
            self.assertEqual(stats["confusion_matrix"], [[4, 1], [1, 4]])
            self.assertEqual(stats["f1"], 0.8)
            self.assertEqual(stats["per_fold"]["4"], [[0, 1], [1, 0]])
            self.assertEqual(stats["per_category"]["DIRTY"], {"total": 5, "misclassified": 1})
            self.assertEqual(stats["threshold"], 0.0)
            self.assertEqual(stats["folds"][0]["threshold"], 0.0)
            self.assertEqual(stats["folds"][0]["calibration_n"], 0)
            self.assertEqual(json.loads((Path(tmp) / "results.json").read_text()), stats)
            self.assertTrue((Path(tmp) / "fold_metrics.csv").is_file())

    def test_heatmap_uses_saved_scores_without_loading_an_encoder(self):
        from coin_data.dataset import write_csv

        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            cache = run / "inputs" / "example"
            cache.mkdir(parents=True)
            (cache / "index.json").write_text(json.dumps([{"image_id": "coin"}]))
            np.save(cache / "images.npy", np.zeros((1, 16, 16, 3), dtype=np.uint8))
            (run / "features.json").write_text(json.dumps({"input_cache": "example", "n_reference": 0}))
            write_csv(run / "predictions.csv", [
                dict(image_id="coin", actual=1, predicted=1, fold=0, threshold=0.4,
                     anomaly_score=0.7, top_patch_indices="3 2 1")
            ])
            np.savez(run / "patch_matches.npz", patch_scores=[[[0.2, 0.5], [0.7, 0.9]]],
                     top_patch_indices=[[3, 2, 1]])
            ijepa_patch_knn.main(["--heatmap", "0", "--output-dir", tmp, "--cache-dir", tmp,
                                  "--checkpoint", "missing.pth"])
            self.assertTrue((run / "map_0.png").read_bytes().startswith(b"\x89PNG"))

    def test_defaults_and_global_constraints(self):
        for module, folder, m in [(ijepa_patch_knn, "ijepa_patch_knn", 3),
                                  (resnet18_global_knn, "resnet18_global_knn", None)]:
            args = module.parse_args([])
            self.assertEqual((args.k, getattr(args, "m", None)), (4, m))
            self.assertEqual(args.output_dir, Path(".coin-cache") / folder)
        for module, argv in [(resnet18_global_knn, ["--m", "3"]), (ijepa_patch_knn, ["--k", "0"]),
                             (ijepa_patch_knn, ["--m", "257"])]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                module.parse_args(argv)

    def test_score_order_is_checked(self):
        meta = [dict(image_id="a", face="number", rotation_ccw_degrees=10)]
        with self.assertRaisesRegex(ValueError, "IDs"):
            score_rows([dict(image_id="b")], meta, [0.8])
        row, = score_rows([dict(image_id="a")], meta, [0.8])
        self.assertEqual(row["anomaly_score"], 0.8)
        self.assertNotIn("top_patch_indices", row)

    def test_frozen_feature_cache(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint = folder / "weights"
            checkpoint.write_bytes(b"synthetic")
            images = np.zeros((3, 224, 224, 3), np.uint8)
            images[1:] = 255
            prepared = Prepared(images, None, [], folder)

            def model(x):
                self.assertFalse(torch.is_grad_enabled())
                return x.mean(dim=(2, 3))

            load = Mock(return_value=model)
            args = (prepared, checkpoint, folder, "cpu", 2)
            with patch.multiple(resnet18_global_knn, SHAPE=(3,), load=load):
                z, _ = resnet18_global_knn.global_features(*args)
                np.testing.assert_allclose(z[:, 0], np.array([-1, 1, 1]) / np.sqrt(3))
                np.testing.assert_array_equal(resnet18_global_knn.global_features(*args)[0], z)
                load.assert_called_once()
                checkpoint.write_bytes(b"replacement weights")
                resnet18_global_knn.global_features(*args)
                self.assertEqual(load.call_count, 2)

    def test_resnet_whole_image(self):
        # Build a small local checkpoint in memory with the standard classifier.
        weights = resnet18(weights=None).state_dict()
        with patch("torch.load", return_value=weights), torch.inference_mode():
            model = resnet18_global_knn.load(None, "cpu")
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            features = model(torch.zeros(2, 3, 224, 224))
            self.assertEqual(features.shape, (2, 512))

    @unittest.skipUnless((Path(__file__).resolve().parents[1] /
                          "vendor/ijepa/src/models/vision_transformer.py").is_file(),
                         "Initialize vendor/ijepa to test upstream equivalence")
    def test_patch_features_keep_meta_token_order(self):
        from src.models.vision_transformer import VisionTransformer

        model = VisionTransformer(img_size=[224], patch_size=14, embed_dim=32, depth=2,
                                  num_heads=4, qkv_bias=True).eval()
        with TemporaryDirectory() as tmp, torch.inference_mode():
            folder = Path(tmp)
            checkpoint = folder / "weights"
            checkpoint.touch()
            images = np.zeros((2, 224, 224, 3), dtype=np.uint8)
            images[1] = 255
            prepared = Prepared(images, None, [], folder)
            with patch.multiple(ijepa_patch_knn, SHAPE=(256, 32), load=Mock(return_value=model)):
                features, _ = ijepa_patch_knn.patch_features(prepared, checkpoint, folder, "cpu", 2)

            inputs = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1
            expected = torch.nn.functional.normalize(model(inputs), dim=-1)
            np.testing.assert_allclose(features, expected.numpy(), rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
