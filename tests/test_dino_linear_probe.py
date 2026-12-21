"""Exercise the frozen DINO probe comparison with synthetic development coins."""
import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw

from coin_data.dataset import FAMILIES, read_csv, write_csv
from DINO.experiments import dino_features, dino_linear_probe as probe
from experiments.utils import encoding, linear_probe


def make_split(root):
    """One good and one defective coin in each fold, in non-sorted fold order."""
    rows = []
    for fold in (4, 2, 3, 0, 1):
        for label in (0, 1):
            category = "DIRTY" if label else "good"
            path = root / FAMILIES[1] / "test" / category / f"coin_{fold}.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (256, 256), (8, 7, 6))
            ImageDraw.Draw(image).ellipse((13, 13, 242, 242), fill=(64 + 128 * label, 96, 120))
            image.save(path)
            rows.append(dict(path=path.relative_to(root).as_posix(), label=label,
                             category=category, fold=fold))
    write_csv(root / "split.csv", rows)
    (root / "weights").touch()
    return rows


def arguments(root):
    return ["--manifest", str(root / "split.csv"), "--dataset-root", str(root),
            "--cache-dir", str(root / "cache"), "--checkpoint", str(root / "weights")]


class DinoProbeTests(unittest.TestCase):
    def test_four_heads_share_one_encoder_pass_and_report_in_manifest_order(self):
        def pool(model, x):
            self.assertFalse(torch.is_grad_enabled())
            torch.testing.assert_close(x[:, :, 0, 0], -torch.ones_like(x[:, :, 0, 0]))
            result = torch.zeros(len(x), 4, 768)
            result[:, :, 0] = x[:, 0, 112, 112, None]
            return result

        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            rows = make_split(root)
            with patch.object(dino_features, "load_encoder") as load, patch.object(
                dino_features, "pool_last_four", side_effect=pool
            ) as encode:
                probe.main(arguments(root) + ["--compare", "--epochs", "1"])
                load.assert_called_once()
                self.assertEqual(encode.call_count, 3)  # One pass with batches of 4, 4 and 2.

            output = root / "cache/dino_linear_probe/comparison_1"
            summary = read_csv(output / "comparison.csv")
            self.assertEqual([(r["blocks"], r["batch_norm"]) for r in summary],
                             [("12", "False"), ("12", "True"), ("9-12", "False"), ("9-12", "True")])
            for name in ("layer12", "layer12_bn", "last4", "last4_bn"):
                folder = output / name
                preds = read_csv(folder / "predictions.csv")
                self.assertEqual([r["image_id"] for r in preds], [r["path"] for r in rows])
                self.assertEqual([int(r["fold"]) for r in preds], [r["fold"] for r in rows])
                report = json.loads((folder / "results.json").read_text())
                self.assertEqual(report["auroc"], 1.0)
                self.assertEqual(report["threshold"], 0.0)
                self.assertFalse(report["final_test_evaluated"])
                self.assertEqual(len(read_csv(folder / "fold_metrics.csv")), 5)
                self.assertTrue((folder / "confusion_matrix.png").is_file())
                meta = json.loads((folder / "metadata.json").read_text())
                self.assertEqual(meta["mode"], f"fixed_{name}")
                self.assertEqual(meta["batch_size"], 32)
                self.assertEqual(meta["normalization"], "shared")

    def test_cache_invalidates_on_normalization_weights_and_input_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = make_split(root)
            args = probe.parse_args(arguments(root))
            self.assertEqual(args.epochs, 40)
            calls = []

            def encode(images, checkpoint, device, batch_size, normalization):
                calls.append(normalization)
                return np.zeros((len(images), 4, 768), dtype=np.float32)

            def load():
                return probe.load_probe_data(args.dataset_root, args.checkpoint, args.cache_dir,
                                             args.manifest, args.device, args.batch_size, args.normalization)

            with patch.object(probe, "pooled_features", encode):
                load()
                load()
                self.assertEqual(calls, [encoding.RGB_NORMALIZATION])
                args.normalization = "imagenet"
                load()
                self.assertEqual(calls[-1], encoding.IMAGENET_NORMALIZATION)
                args.checkpoint.write_bytes(b"new model")
                load()
                photo = root / rows[0]["path"]
                photo.write_bytes(photo.read_bytes() + b"extra")
                load()
                self.assertEqual(len(calls), 4)

    def test_final_block_and_last_four_select_the_expected_features(self):
        features = np.arange(80).reshape(10, 4, 2)
        labels = np.arange(10) % 2
        folds = np.arange(10) // 2
        data = ([dict(category="example")] * 10, list(map(str, range(10))), labels, folds, features)
        with TemporaryDirectory() as tmp, patch.object(
            linear_probe.evaluation, "save_confusion_matrix"
        ):
            for four in (True, False):
                def predict(x, y, fold_ids, **settings):
                    expected = features.reshape(10, -1) if four else features[:, -1]
                    np.testing.assert_array_equal(x, expected)
                    np.testing.assert_array_equal(fold_ids, folds)
                    return 2 * y - 1

                linear_probe.fixed_probe(data, Path(tmp), 40, config={}, layer=12, method=probe.METHOD,
                                         last_four=four, predict=predict)


if __name__ == "__main__":
    unittest.main()
