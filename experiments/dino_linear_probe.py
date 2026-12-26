"""Train four linear probes on frozen DINOv1 ViT-B/16 features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coin_data.cache import DEFAULT_CACHE, RGB_PROFILES, cached_folder, file_info, prepare
from coin_data.dataset import MANIFEST
from experiments.utils import dino_features, encoding, linear_probe

METHOD = "DINOv1 ViT-B/16 linear probe · Masked RGB"


def pooled_features(images, checkpoint, device, batch_size, normalization):
    """Encode each input once for all four classifiers."""
    torch.set_num_threads(6)
    model = dino_features.load_encoder(checkpoint, device)
    batches = encoding.encode_batches(
        images, lambda x: dino_features.pool_last_four(model, x),
        device=device, batch_size=batch_size, normalization=normalization,
    )
    return torch.cat([pooled for pooled, _ in batches]).numpy()


def load_probe_data(dataset_root, checkpoint, cache_dir, manifest, device, batch_size,
                    normalization, *, quadratic_targets=None, region="coin"):
    """Read only the development split, keeping the published fold and row order."""
    rows, ids, labels, folds, paths = linear_probe.load_manifest(manifest, dataset_root)
    development = [dict(image_id=name, path=path) for name, path in zip(ids, paths, strict=True)]
    prepared = prepare(Path.cwd(), reference=[], development=development, cache_dir=cache_dir,
                       orientation="original", size=224, quadratic_targets=quadratic_targets, region=region)
    device = encoding.resolve_device(device)
    mean, std = encoding.NORMALIZATIONS[normalization]
    settings = dict(
        encoder="DINOv1 ViT-B/16", checkpoint=file_info(checkpoint),
        input_cache=prepared.directory.name,
        preprocessing_version=RGB_PROFILES[region],
        pooling="patch_mean_blocks_9_12_final_norm", dtype="float32",
        normalization=normalization, mean=mean, std=std,
        image_ids=ids, labels=labels.tolist(), folds=folds.tolist(),
        device=str(device), batch_size=batch_size, torch=str(torch.__version__),
    )

    def build(folder):
        features = pooled_features(prepared.images, checkpoint, device, batch_size, (mean, std))
        np.save(folder / "features.npy", features)

    cache = cached_folder(cache_dir / "dino_linear_probe" / "features", settings, build)
    features = np.load(cache / "features.npy")
    expected = (len(rows), 4, dino_features.EMBED_DIM)
    if features.shape != expected or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError(f"Expected finite float32 features with shape {expected}")
    config = dict(
        encoder=settings["encoder"], device=str(device), encoder_batch_size=batch_size,
        manifest=str(manifest), checkpoint=str(checkpoint), feature_cache=str(cache),
        normalization=normalization, mean=mean, std=std,
    )
    return (rows, ids, labels, folds, features), config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Compare all four probes at fixed settings")
    parser.add_argument("--epochs", type=int, default=linear_probe.EPOCHS)
    parser.add_argument("--dataset-root", type=Path, help="Parent of the two original dataset folders")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=dino_features.DEFAULT_CHECKPOINT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=4,
                        help="Encoder batch size. The linear heads always train in batches of 32.")
    parser.add_argument("--normalization", choices=encoding.NORMALIZATIONS, default="shared",
                        help="Use mean and standard deviation 0.5 per channel (default) or ImageNet statistics.")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    return args


def run(dataset_root=None, checkpoint=dino_features.DEFAULT_CHECKPOINT, *, cache_dir=DEFAULT_CACHE,
        device="cpu", batch_size=4, normalization="shared", manifest=MANIFEST,
        epochs=linear_probe.EPOCHS, compare=False, output_dir=None):
    """Fit the default head or all four heads on identical held-out folds."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Pass --checkpoint with the location of {checkpoint.name}")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    data, config = load_probe_data(dataset_root, checkpoint, cache_dir, manifest,
                                   device, batch_size, normalization)
    suffix = "" if normalization == "shared" else "_imagenet"
    base = cache_dir / f"dino_linear_probe{suffix}"
    if compare:
        train = linear_probe.compare_probes
        output = output_dir or base / f"comparison_{epochs}"
    else:
        train = linear_probe.fixed_probe
        output = output_dir or base / f"masked_rgb_{epochs}"
    return train(data, output, epochs, config=config, layer=12, method=METHOD)


def main(argv=None):
    result = run(**vars(parse_args(argv)))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    main()
