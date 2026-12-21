"""Train a last-four-block BatchNorm + linear probe on frozen DINO ViT-B/16 features.

Inputs are used as given. The feature cache is never compared with the images or the
checkpoint, so delete .coin-cache/dino_voting/cache/*.npz after re-running dino_preprocess_coins.py or changing the weights.
--mode smoke runs on a few random coins with its own cache and run folders, only to check the pipeline.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from experiments.dino_evaluate_voting import locations, summarize
from experiments.dino_preprocess_coins import image_id, read_csv


ROOT = Path(__file__).resolve().parents[1]


@contextlib.contextmanager
def single_thread():
    """Train on one thread, as in the recorded runs, then restore the caller's thread count."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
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
    norm = nn.BatchNorm1d(width, momentum=1.0, dtype=train_features.dtype) if batch_norm else None
    model = linear
    if norm is not None:
        # Measure the training mean and variance once. eval() fixes these during fitting.
        with torch.no_grad():
            norm(train_features)
        model = nn.Sequential(norm, linear).eval()

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    binary_loss = nn.BCEWithLogitsLoss()
    training_data = TensorDataset(train_features, train_labels.to(train_features.dtype))
    batches = DataLoader(training_data, batch_size=batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))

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


def evaluate_probes(layer12_features, last4_features, labels, folds, *, learning_rate, epochs,
                    batch_size, momentum, l2_strength, seed):
    """Score one SGD setting on the same five folds for each of the four classifiers."""
    labels = torch.as_tensor(labels, device="cpu")
    folds = torch.as_tensor(folds, device="cpu")

    matrices = {}
    for name, features in [("layer12", layer12_features), ("last4", last4_features)]:
        features = torch.as_tensor(features, dtype=torch.float64, device="cpu")

        for batch_norm in [False, True]:
            counts = torch.zeros((2, 2), dtype=torch.int64)
            for fold in range(5):
                training = folds != fold
                validation = folds == fold
                model = fit_model(
                    features[training], labels[training], learning_rate=learning_rate,
                    epochs=epochs, batch_size=batch_size, momentum=momentum,
                    l2_strength=l2_strength, seed=seed, batch_norm=batch_norm,
                )
                with torch.no_grad():
                    logits = model(features[validation]).squeeze(1)
                    predictions = (logits > 0).long()
                for actual, predicted in zip(labels[validation].tolist(), predictions.tolist()):
                    counts[actual, predicted] += 1
            key = name + "_bn" if batch_norm else name
            matrices[key] = counts.numpy()
    return matrices


def save_confusion_matrices(matrices, settings, output_path):
    """Draw one matrix per classifier. Rows are actual classes and columns are predictions."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 8), layout="constrained")
    axes = figure.subplots(2, 2)
    panels = [
        ("layer12", "Layer 12 · Linear"), ("last4", "Last four layers · Linear"),
        ("layer12_bn", "Layer 12 · BatchNorm + Linear"), ("last4_bn", "Last four layers · BatchNorm + Linear"),
    ]
    largest_count = max(counts.max() for counts in matrices.values())
    for ax, (name, title) in zip(axes.flat, panels):
        counts = matrices[name]
        accuracy = counts.trace() / counts.sum()
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=largest_count)
        learning_rate, epochs = settings[name]
        ax.set_title(f"{title}\nLearning rate {learning_rate}, {epochs} epochs\n"
                     f"Validation accuracy {accuracy:.1%} ({counts.trace()}/{counts.sum()})")
        ax.set_xticks([0, 1], labels=["Good", "Defective"])
        ax.set_yticks([0, 1], labels=["Good", "Defective"])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        for row in range(2):
            for column in range(2):
                count = counts[row, column]
                color = "white" if count > largest_count / 2 else "black"
                ax.text(column, row, str(count), ha="center", va="center", color=color)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180)


def smoke_subset(ids, labels, folds, per_group, seed):
    """Positions of per_group random coins in every fold and class.

    The draw depends only on the image IDs, so the original and the transformed manifests give the same coins.
    """
    rng = random.Random(seed)
    drawn = set()
    for fold in range(5):
        for label in (0, 1):
            group = sorted(i for i, f, y in zip(ids, folds, labels) if f == fold and y == label)
            drawn.update(rng.sample(group, per_group))
    return [position for position, identity in enumerate(ids) if identity in drawn]


def load_manifest(manifest, variant, dataset_root, smoke_coins=0, seed=0):
    """Read the development manifest. Original images are found under dataset_root by image ID.

    With smoke_coins > 0 only that many random coins per fold and class are kept.
    """
    rows = read_csv(manifest)
    ids = [r.get('image_id') or image_id(r['path']) for r in rows]
    labels = np.array([int(r['label']) for r in rows])
    folds = np.array([int(r['fold']) for r in rows])
    paths = [dataset_root / identity if variant == 'original' else (manifest.parent / row['path']).resolve()
             for identity, row in zip(ids, rows)]
    if smoke_coins:
        keep = smoke_subset(ids, labels, folds, smoke_coins, seed)
        rows, ids, paths = [rows[i] for i in keep], [ids[i] for i in keep], [paths[i] for i in keep]
        labels, folds = labels[keep], folds[keep]
    return rows, ids, labels, folds, paths


def load_probe_data(config, args):
    manifest = args.manifest or ROOT / config['manifest']
    smoke_coins = config['smoke_coins'] if config['mode'] == 'smoke' else 0
    rows, ids, labels, folds, paths = load_manifest(manifest, config['variant'], args.dataset_root,
                                                    smoke_coins, config['seed'])
    cache = args.feature_cache or ROOT / config['feature_cache']
    if cache.exists():
        with np.load(cache) as saved:
            features = saved['features']
    else:
        from experiments.utils.dino_features import extract_features
        print(f"Extracting features for {len(paths)} images on {config['device']}; "
              'nothing is printed until all of them are done.', flush=True)
        features = extract_features(paths, args.checkpoint or ROOT / config['checkpoint'],
                                    batch_size=config['encoder_batch_size'],
                                    device=config['device']).numpy()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, features=features)
    return rows, ids, labels, folds, features


def fixed_probe(config, args):
    rows, ids, labels, folds, features = load_probe_data(config, args)
    torch.manual_seed(config['seed'])
    x = torch.from_numpy(features.reshape(len(rows), -1)).double()
    y, fold_ids = torch.from_numpy(labels), torch.from_numpy(folds)
    logits = np.empty(len(rows), dtype=np.float64)
    output = args.output_dir or ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    with single_thread():
        for fold in range(5):
            train, validation = fold_ids != fold, fold_ids == fold
            head = fit_model(x[train], y[train], learning_rate=config['learning_rate'],
                             epochs=config['epochs'], batch_size=config['batch_size'],
                             momentum=config['momentum'], l2_strength=config['l2_strength'],
                             seed=config['seed'], batch_norm=True)
            with torch.no_grad():
                logits[validation.numpy()] = head(x[validation]).squeeze(1).numpy()
    predictions = (logits > 0).astype(int)
    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, lineterminator='\n',
                                fieldnames=['image_id', 'category', 'fold', 'actual', 'predicted', 'logit'])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow(dict(image_id=ids[i], category=row['category'], fold=int(folds[i]),
                                 actual=int(labels[i]), predicted=int(predictions[i]), logit=float(logits[i])))
    result = summarize(rows, labels, folds, predictions)
    result.update(epochs=config['epochs'], variant=config['variant'])
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    metadata = dict(config, prediction_kind='out_of_fold', encoder_frozen=True,
                    head='BatchNorm_fixed_fold_training_statistics_then_linear',
                    probe_dtype='float64', pytorch=torch.__version__, feature_dtype=str(features.dtype),
                    feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                    prediction_sha256=hashlib.sha256((output / 'predictions.csv').read_bytes()).hexdigest(),
                    final_test_evaluated=False)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


def run_grid(config, args, grid):
    """Sweep the learning rate and epoch count over all four probe heads."""
    _, _, labels, folds, features = load_probe_data(config, args)
    torch.manual_seed(config['seed'])
    best_matrices, best_settings = {}, {}
    trials = []
    with single_thread():
        for learning_rate in grid['learning_rates']:
            for epochs in grid['epochs']:
                matrices = evaluate_probes(
                    features[:, -1, :], features.reshape(len(features), -1), labels, folds,
                    learning_rate=learning_rate, epochs=epochs,
                    batch_size=config['batch_size'], momentum=config['momentum'],
                    l2_strength=config['l2_strength'], seed=config['seed'])
                trials.append(dict(learning_rate=learning_rate, epochs=epochs,
                                   correct={name: int(cm.trace()) for name, cm in matrices.items()}))
                for name, cm in matrices.items():
                    if name not in best_matrices or cm.trace() > best_matrices[name].trace():
                        best_matrices[name] = cm
                        best_settings[name] = (learning_rate, epochs)
    output = args.output_dir or ROOT / config['work_dir'] / f"runs/sgd_grid_{config['variant']}"
    output.mkdir(parents=True, exist_ok=True)
    save_confusion_matrices(best_matrices, best_settings, output / 'confusion_matrices.png')
    result = dict(trials=trials, best_settings=best_settings,
                  confusion_matrices={name: cm.tolist() for name, cm in best_matrices.items()})
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/dino_linear_probe.yaml')
    parser.add_argument('--grid-search', action='store_true',
                        help='Run the four-head SGD sweep over the configured grid (--epochs is ignored)')
    parser.add_argument('--variant', choices=['original', 'transformed'], default='original')
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full',
                        help='smoke: a few random coins (smoke_coins per fold and class) with separate '
                             'cache and run folders, only to check the pipeline')
    parser.add_argument('--epochs', type=int, help='Override the configured training duration')
    parser.add_argument('--dataset-root', type=Path, default=ROOT,
                        help='Parent of the two original dataset folders (default: project root)')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--feature-cache', type=Path, help='NPZ feature cache; created if absent')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    grid = config.pop('grid_search')
    if args.epochs is not None:
        config['epochs'] = args.epochs
    work = locations(config, args.mode)[0].relative_to(ROOT).as_posix()
    config.update(mode=args.mode, probe='fixed_last4_bn', variant=args.variant, work_dir=work,
                  feature_cache=f'{work}/cache/{args.variant}_last4_float32.npz',
                  output_dir=f"{work}/runs/{args.variant}_{config['epochs']}")
    if args.variant == 'transformed':
        config['manifest'] = '.coin-cache/dino_voting/data/preprocessed/supervised_5fold.csv'
    if args.grid_search:
        run_grid(config, args, grid)
    else:
        fixed_probe(config, args)


if __name__ == '__main__':
    main()
