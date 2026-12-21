"""Check DINO pooling and matching without external weights."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from coin_data.cache import Prepared
from DINO.experiments import dino_features as dino
from experiments.utils import encoding


class DinoFeaturesTests(unittest.TestCase):
    def test_patch_order_and_pooling_match_the_original_probe(self):
        # Use the vendored transformer with narrow layers so CI needs no checkpoint.
        with patch.object(sys, "path", [str(dino.UPSTREAM), *sys.path]):
            from DINO.vendor.dino import vision_transformer as vit
            from DINO.archive.experiments.dino_features import _pool_last_four

        def tiny(patch_size):
            return vit.VisionTransformer(patch_size=patch_size, embed_dim=24, depth=12, num_heads=3)

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(42)
            original = tiny(16).eval()
            with patch.object(vit, "vit_base", side_effect=tiny), patch(
                "torch.load", return_value=original.state_dict()
            ):
                extractor = dino.load_patch_encoder(Path("unused"), "cpu")
            self.assertFalse(extractor.training)
            self.assertFalse(any(p.requires_grad for p in extractor.parameters()))
            images = torch.rand(2, 3, 224, 224)
            patches = extractor(images)
            pooled = dino.pool_last_four(extractor.encoder, images)
            self.assertEqual(patches.shape, (2, 196, 24))
            self.assertEqual(pooled.shape, (2, 4, 24))
            expected = original.get_intermediate_layers(images, n=1)[0][:, 1:]
            torch.testing.assert_close(patches, expected)
            torch.testing.assert_close(pooled, _pool_last_four(original, images))
            torch.testing.assert_close(patches.mean(dim=1), pooled[:, -1])

    def test_encoder_cache_separates_normalizations(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            checkpoint = folder / "weights"
            checkpoint.touch()
            image = np.full((1, 224, 224, 3), 64, dtype=np.uint8)
            prepared = Prepared(image, None, [], folder)
            load = Mock(return_value=lambda x: x[:, :, 0, 0])
            args = (prepared, checkpoint, folder, "cpu", 1)
            opts = dict(method="tiny", shape=(3,), load=load)
            shared, _ = encoding.extract(*args, **opts)
            other, _ = encoding.extract(*args, **opts, normalization=encoding.IMAGENET_NORMALIZATION)
            again, _ = encoding.extract(*args, **opts, normalization=encoding.RGB_NORMALIZATION)
            self.assertEqual(load.call_count, 2)
            np.testing.assert_allclose(shared, again)
            self.assertFalse(np.allclose(shared, other))
            np.testing.assert_allclose(np.linalg.norm(other[0]), 1, atol=1e-6)
            del shared, other, again


if __name__ == "__main__":
    unittest.main()
