"""Train a linear probe on frozen I-JEPA features from RGB coins on black."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import image_id, read_csv, write_csv
from coin_data.preprocess import MASKED_RGB_VERSION
from evaluation import evaluation
from experiments.utils import encoding
from experiments.utils.reporting import save_report

ROOT = Path(__file__).resolve().parents[1]

# The fixed probe and the grid use the same optimizer and shuffle order.
LEARNING_RATE = 0.01
EPOCHS = 40
SGD = dict(batch_size=32, momentum=0.0, l2_strength=1 / 704, seed=42)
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


def load_manifest(manifest, dataset_root=None):
    """Resolve original TIFFs in the same order as the development manifest."""
    rows = read_csv(manifest)
    ids = [image_id(r["path"]) for r in rows]
    if any(not identity.endswith(".tif") for identity in ids):
        raise ValueError("The I-JEPA probe expects a manifest of original .tif photographs")
    labels = np.array([int(r["label"]) for r in rows])
    folds = np.array([int(r["fold"]) for r in rows])
    if len(ids) != len(set(ids)) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Duplicate image IDs or invalid labels")
    if set(folds) != set(range(5)):
        raise ValueError("Expected five development folds numbered 0–4")
    if dataset_root is None:
        paths = [(manifest.parent / row["path"]).resolve() for row in rows]
    else:
        paths = [dataset_root / identity for identity in ids]
    return rows, ids, labels, folds, paths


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


@contextlib.contextmanager
def single_thread():
    """Reproduce the single-threaded probe runs with the same initial seed."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(SGD["seed"])
        yield
    finally:
        torch.set_num_threads(threads)


def fit_model(train_features, train_labels, *, learning_rate, epochs, batch_size,
              momentum, l2_strength, seed, batch_norm=False):
    """Train a linear classifier with one SGD update per batch."""
    width = train_features.shape[1]
    linear = nn.Linear(width, 1, dtype=train_features.dtype)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    norm = nn.BatchNorm1d(width, dtype=train_features.dtype) if batch_norm else None
    model = nn.Sequential(norm, linear) if batch_norm else linear

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    binary_loss = nn.BCEWithLogitsLoss()
    training_data = TensorDataset(train_features, train_labels.to(train_features.dtype))
    batches = DataLoader(training_data, batch_size=batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))

    # BatchNorm uses each training batch and accumulates running statistics for validation.
    model.train()
    for _ in range(epochs):
        for batch_features, batch_labels in batches:
            optimizer.zero_grad()
            logits = model(batch_features).squeeze(1)
            penalty = linear.weight.square().sum()
            if norm is not None:
                penalty = penalty + norm.weight.square().sum()
            loss = binary_loss(logits, batch_labels) + (l2_strength / 2) * penalty
            loss.backward()
            optimizer.step()
    return model.eval()


def out_of_fold_logits(features, labels, folds, *, batch_norm=True, **settings):
    """Fit a fresh head per fold and return held-out logits in manifest order."""
    x = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    y = torch.as_tensor(labels, device="cpu")
    fold_ids = torch.as_tensor(folds, device="cpu")
    if set(fold_ids.tolist()) != set(range(5)):
        raise ValueError("Expected five development folds numbered 0–4")
    logits = np.empty(len(y), dtype=np.float64)
    for fold in range(5):
        held = fold_ids == fold
        head = fit_model(x[~held], y[~held], batch_norm=batch_norm, **settings)
        with torch.no_grad():
            logits[held.numpy()] = head(x[held]).squeeze(1).numpy()
    return logits


def probe_predictions(logits):
    """The fixed probe and its optional grid search both use a strict zero cutoff."""
    return (np.asarray(logits) > 0).astype(int)


def evaluate_probes(last_features, last4_features, labels, folds, *, layer=32, **settings):
    """Compare one block and four blocks, each with and without BatchNorm."""
    matrices = {}
    for name, features in [(f"layer{layer}", last_features), ("last4", last4_features)]:
        for batch_norm in (False, True):
            logits = out_of_fold_logits(features, labels, folds, batch_norm=batch_norm, **settings)
            key = name + "_bn" if batch_norm else name
            matrices[key] = evaluation.confusion_counts(labels, probe_predictions(logits))
    return matrices


def probe_name(last_four, batch_norm):
    blocks = "last4" if last_four else "layer32"
    return blocks + ("_bn" if batch_norm else "")


def report_probe(rows, output, *, metadata=None):
    """Classify held-out logits and retain the per-fold and per-category probe counts."""
    predicted = probe_predictions([row["logit"] for row in rows])
    actual = np.array([row["actual"] for row in rows])
    folds = np.array([row["fold"] for row in rows])
    if set(folds) != set(range(5)):
        raise ValueError("Expected folds 0 through 4")
    categories = np.array([row["category"] for row in rows])
    errors = actual != predicted

    per_fold = {}
    for fold in range(5):
        held = folds == fold
        per_fold[str(fold)] = evaluation.confusion_counts(actual[held], predicted[held]).tolist()
    per_category = {}
    for category in np.unique(categories):
        subset = categories == category
        per_category[category] = dict(total=int(subset.sum()), misclassified=int(errors[subset].sum()))

    details = dict(metadata or {})
    details.update(decision_rule="logit > 0", threshold=0.0, threshold_selection="fixed_zero",
                   total=len(rows), errors=int(errors.sum()), matrix_axes="rows=actual, columns=predicted",
                   per_fold=per_fold, per_category=per_category)
    decisions = [dict(row, predicted=int(y)) for row, y in zip(rows, predicted, strict=True)]
    fold_details = {fold: dict(threshold=0.0, calibration_n=0) for fold in range(5)}
    return save_report(decisions, output, method="I-JEPA linear probe · Masked RGB",
                       score_column="logit", metadata=details, fold_details=fold_details)


def fixed_probe(data, output, epochs=EPOCHS, *, last_four=True, batch_norm=True, config=ENCODER):
    """Fit a probe at the fixed learning rate and save one held-out decision per image."""
    rows, ids, labels, folds, features = data
    inputs = features.reshape(len(rows), -1) if last_four else features[:, -1, :]
    name = probe_name(last_four, batch_norm)
    with single_thread():
        logits = out_of_fold_logits(inputs, labels, folds, batch_norm=batch_norm,
                                    learning_rate=LEARNING_RATE, epochs=epochs, **SGD)
    scored = [
        dict(image_id=identity, category=row["category"], fold=int(fold),
             actual=int(label), logit=float(logit))
        for identity, row, fold, label, logit in zip(ids, rows, folds, labels, logits, strict=True)
    ]
    run = dict(epochs=epochs, variant="original", preprocessing_version=MASKED_RGB_VERSION)
    result = report_probe(scored, output, metadata=run)
    metadata = dict(
        **run, **SGD, **config, learning_rate=LEARNING_RATE, mode=f"fixed_{name}",
        output_dir=output.as_posix(),
        prediction_kind="out_of_fold", encoder_frozen=True,
        head="BatchNorm1d_minibatch_then_linear" if batch_norm else "linear",
        encoder_dtype="float32", probe_dtype="float64", pytorch=torch.__version__,
        final_test_evaluated=False,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result


def compare_probes(data, output, epochs=EPOCHS, config=ENCODER):
    """Vary only the encoder blocks and BatchNorm, using the same five folds."""
    summary = []
    for blocks, last_four in [("32", False), ("29-32", True)]:
        for batch_norm in (False, True):
            folder = output / probe_name(last_four, batch_norm)
            result = fixed_probe(data, folder, epochs, last_four=last_four,
                                 batch_norm=batch_norm, config=config)
            summary.append(dict(blocks=blocks, batch_norm=batch_norm,
                                f1=result["f1"], auroc=result["auroc"]))
    write_csv(output / "comparison.csv", summary, lineterminator="\n")
    return summary


def save_probe_grid(matrices, settings, output_path, *, layer):
    """Compare the four I-JEPA classifiers on a common color scale."""

    figure = Figure(figsize=(9, 8), layout="constrained")
    axes = figure.subplots(2, 2)
    panels = [
        (f"layer{layer}", f"Layer {layer} · Linear"),
        ("last4", "Last four layers · Linear"),
        (f"layer{layer}_bn", f"Layer {layer} · BatchNorm + Linear"),
        ("last4_bn", "Last four layers · BatchNorm + Linear"),
    ]
    largest_count = max(counts.max() for counts in matrices.values())
    for ax, (name, title) in zip(axes.flat, panels):
        counts = matrices[name]
        accuracy = counts.trace() / counts.sum()
        evaluation.draw_matrix(ax, counts, labels=("Good", "Defective"), maximum=largest_count)
        learning_rate, epochs = settings[name]
        ax.set_title(f"{title}\nLearning rate {learning_rate}, {epochs} epochs\n"
                     f"Validation accuracy {accuracy:.1%} ({counts.trace()}/{counts.sum()})")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)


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
    save_probe_grid(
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
