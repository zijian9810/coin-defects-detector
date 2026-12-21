"""Train a linear probe on frozen I-JEPA features from RGB coins on black."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.preprocess import MASKED_RGB_VERSION
from evaluation import evaluation
from experiments.utils import encoding, linear_probe
from experiments.utils.linear_probe import (
    EPOCHS, LEARNING_RATE, SGD, fit_model, load_manifest, single_thread,
)

ROOT = Path(__file__).resolve().parents[1]

METHOD = "I-JEPA linear probe · Masked RGB"
GRID_LEARNING_RATES = (0.001, 0.01, 0.1)
GRID_EPOCHS = (5, 10, 20)

ENCODER = dict(
    device="cpu",
    encoder_batch_size=4,
    checkpoint="pretrained/IN1K-vit.h.14-300e.pth.tar",
    manifest="processed_data/supervised_5fold.csv",
    feature_cache=".coin-cache/ijepa_linear_probe/masked_rgb_last4_float32.npz",
)

# Meta's source tree uses absolute imports from src.
UPSTREAM = ROOT / "vendor" / "ijepa"
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))


def load(checkpoint, device, *, dtype=torch.float32):
    """Load and freeze the I-JEPA ViT-H/14 target encoder."""
    from src.models.vision_transformer import vit_huge

    payload = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    model = vit_huge(img_size=[224], patch_size=14)
    weights = {name.removeprefix("module."): value for name, value in payload["target_encoder"].items()}
    model.load_state_dict(weights, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=dtype)


def pool_last_four(model, images):
    """Return one vector per coin per layer, in order from layer 29 to layer 32."""
    # Every image is 224 × 224, so each patch has a matching position in pos_embed.
    tokens = model.patch_embed(images) + model.pos_embed
    pooled = []
    for layer_number, block in enumerate(model.blocks, start=1):
        tokens = block(tokens)
        if layer_number == 32:
            tokens = model.norm(tokens)  # Meta normalizes the final layer's output.
        if layer_number >= 29:
            pooled.append(tokens.mean(dim=1, dtype=torch.float32))  # Average over patches.
    return torch.stack(pooled, dim=1)


def pooled_features(images, checkpoint, device, batch_size):
    """Return one pooled vector per coin for each of the final four blocks."""
    torch.set_num_threads(6)
    target = encoding.resolve_device(device)
    model = load(checkpoint, target)
    batches = encoding.encode_batches(
        images, lambda x: pool_last_four(model, x), device=target, batch_size=batch_size,
    )
    return torch.cat([pooled for pooled, _ in batches]).numpy()


def cache_metadata(ids, labels, folds):
    return {"image_ids": ids, "labels": labels.tolist(), "folds": folds.tolist(),
            "variant": "original", "preprocessing_version": MASKED_RGB_VERSION,
            "encoder": "IN1K-vit.h.14-300e/target_encoder", "encoder_dtype": "float32",
            "pooling": "patch_mean_blocks_29_32_final_norm",
            "input": "masked_RGB_bilinear_224_mean_std_0.5"}


def load_probe_data(config, args):
    """Read the development split in order and reuse compatible pooled features."""
    manifest = args.manifest or ROOT / config["manifest"]
    rows, ids, labels, folds, paths = load_manifest(manifest, args.dataset_root)

    def compute():
        # Paths already include the dataset root or the manifest's parent directory.
        development = [dict(image_id=name, path=path) for name, path in zip(ids, paths, strict=True)]
        prepared = prepare(Path.cwd(), reference=[], development=development, cache_dir=args.cache_dir,
                           orientation="original", size=224)
        return pooled_features(prepared.images, args.checkpoint or ROOT / config["checkpoint"],
                               config["device"], config["encoder_batch_size"])

    cache = args.feature_cache or ROOT / config["feature_cache"]
    features = encoding.cached_npz(cache, cache_metadata(ids, labels, folds), compute)
    if (features.shape != (len(rows), 4, 1280) or features.dtype != np.float32
            or not np.isfinite(features).all()):
        raise ValueError("Expected finite float32 features with shape [N, 4, 1280]")
    return rows, ids, labels, folds, features


def out_of_fold_logits(features, labels, folds, *, batch_norm=True, **settings):
    return linear_probe.out_of_fold_logits(features, labels, folds, fit=fit_model,
                                          batch_norm=batch_norm, **settings)


def evaluate_probes(last_features, last4_features, labels, folds, *, layer=32, **settings):
    """Compare one block and four blocks, each with and without BatchNorm."""
    matrices = {}
    for name, features in [(f"layer{layer}", last_features), ("last4", last4_features)]:
        for batch_norm in (False, True):
            logits = out_of_fold_logits(features, labels, folds, batch_norm=batch_norm, **settings)
            key = name + "_bn" if batch_norm else name
            matrices[key] = evaluation.confusion_counts(labels, evaluation.probe_predictions(logits))
    return matrices


def probe_name(last_four, batch_norm):
    return linear_probe.probe_name(last_four, batch_norm, layer=32)


def fixed_probe(data, output, epochs=EPOCHS, *, last_four=True, batch_norm=True, config=ENCODER):
    return linear_probe.fixed_probe(data, output, epochs, layer=32, config=config, method=METHOD,
                                    last_four=last_four, batch_norm=batch_norm,
                                    predict=out_of_fold_logits)


def compare_probes(data, output, epochs=EPOCHS, config=ENCODER):
    return linear_probe.compare_probes(data, output, epochs, layer=32, config=config, method=METHOD,
                                      predict=out_of_fold_logits)


def run_grid(data, output, *, layer=32):
    """Keep the first setting with the highest accuracy for each head."""
    _, _, labels, folds, features = data
    last = features[:, -1, :]
    last4 = features.reshape(len(features), -1)
    best_matrices, best_settings, trials = {}, {}, []
    with single_thread():
        for rate in GRID_LEARNING_RATES:
            for epochs in GRID_EPOCHS:
                matrices = evaluate_probes(last, last4, labels, folds, layer=layer,
                                           learning_rate=rate, epochs=epochs, **SGD)
                trials.append(dict(learning_rate=rate, epochs=epochs,
                                   correct={name: int(cm.trace()) for name, cm in matrices.items()}))
                for name, cm in matrices.items():
                    if name not in best_matrices or cm.trace() > best_matrices[name].trace():
                        best_matrices[name] = cm
                        best_settings[name] = (rate, epochs)
    evaluation.save_probe_grid(
        best_matrices, best_settings, output / "confusion_matrices.png", layer=layer,
    )
    result = dict(trials=trials, best_settings=best_settings,
                  confusion_matrices={name: cm.tolist() for name, cm in best_matrices.items()})
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="Compare all four probes at fixed settings")
    mode.add_argument("--grid-search", action="store_true", help="Run the previous four-head SGD sweep")
    # Older RGB commands explicitly selected the original input.
    parser.add_argument("--variant", choices=["original"], help=argparse.SUPPRESS)
    parser.add_argument("--epochs", type=int, help=f"Training epochs (default {EPOCHS})")
    parser.add_argument("--dataset-root", type=Path, help="Parent of the two original dataset folders")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / DEFAULT_CACHE,
                        help="Cache for prepared images")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--feature-cache", type=Path, help="Verified NPZ cache, created if absent")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.grid_search and args.epochs is not None:
        parser.error("--grid-search uses GRID_EPOCHS, so omit --epochs")
    epochs = EPOCHS if args.epochs is None else args.epochs
    if epochs < 1:
        parser.error("epochs must be positive")
    config = ENCODER.copy()
    for key in ("manifest", "checkpoint", "feature_cache"):
        if getattr(args, key):
            config[key] = str(getattr(args, key))
    data = load_probe_data(config, args)
    base = ROOT / DEFAULT_CACHE / "ijepa_linear_probe"
    if args.grid_search:
        result = run_grid(data, args.output_dir or base / "sgd_grid_masked_rgb")
    elif args.compare:
        result = compare_probes(data, args.output_dir or base / f"comparison_{epochs}", epochs, config)
    else:
        result = fixed_probe(data, args.output_dir or base / f"masked_rgb_{epochs}", epochs, config=config)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
