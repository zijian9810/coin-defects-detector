"""Train a last-four-block BatchNorm + linear probe on frozen I-JEPA features."""
import argparse
import csv
import hashlib
import json
import numpy as np
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


JEPA_DIR = Path(__file__).resolve().parents[1]
ROOT = JEPA_DIR.parent


def fit_model(train_features, train_labels, *, learning_rate, epochs, batch_size,
              momentum, l2_strength, seed, batch_norm=False):
    """Train a linear classifier with one SGD update per batch."""
    width = train_features.shape[1]
    linear = nn.Linear(width, 1, dtype=train_features.dtype)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    model = linear
    if batch_norm:
        norm = nn.BatchNorm1d(width, momentum=1.0, dtype=train_features.dtype)
        # Measure the training mean and variance once. eval() fixes these during fitting.
        with torch.no_grad():
            norm(train_features)
        model = nn.Sequential(norm, linear).eval()

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
    binary_loss = nn.BCEWithLogitsLoss()
    training_data = TensorDataset(train_features, train_labels.to(train_features.dtype))
    batches = DataLoader(training_data, batch_size=batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))

    for epoch in range(epochs):
        for batch_features, batch_labels in batches:
            optimizer.zero_grad()
            logits = model(batch_features).squeeze(1)
            penalty = linear.weight.square().sum()
            if batch_norm:
                penalty = penalty + norm.weight.square().sum()
            loss = binary_loss(logits, batch_labels) + (l2_strength / 2) * penalty
            loss.backward()
            optimizer.step()
    return model.eval()



def evaluate_probes(layer32_features, last4_features, labels, folds, *, learning_rate, epochs,
                    batch_size, momentum, l2_strength, seed):
    """Score one SGD setting on the same five folds for each of the four classifiers."""
    labels = torch.as_tensor(labels, device="cpu")
    folds = torch.as_tensor(folds, device="cpu")

    matrices = {}
    for name, features in [("layer32", layer32_features), ("last4", last4_features)]:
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
        ("layer32", "Layer 32 · Linear"), ("last4", "Last four layers · Linear"),
        ("layer32_bn", "Layer 32 · BatchNorm + Linear"), ("last4_bn", "Last four layers · BatchNorm + Linear"),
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


def load_manifest(manifest, variant, dataset_root=None):
    from preprocess_coins import image_id, read_csv, VERSION
    rows = read_csv(manifest)
    ids = [r.get('image_id') or image_id(r['path']) for r in rows]
    labels = np.array([int(r['label']) for r in rows])
    folds = np.array([int(r['fold']) for r in rows])
    if len(ids) != len(set(ids)) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Duplicate image IDs or invalid labels')
    if set(folds) != set(range(5)):
        raise ValueError('Expected five development folds numbered 0–4')
    if variant == 'transformed' and any(r.get('preprocessing_version') != VERSION for r in rows):
        raise ValueError('Transformed manifest has missing or incompatible preprocessing provenance')
    paths = [dataset_root / identity if variant == 'original' and dataset_root else
             (manifest.parent / row['path']).resolve() for identity, row in zip(ids, rows)]
    return rows, ids, labels, folds, paths


def cache_metadata(ids, labels, folds, variant):
    from preprocess_coins import VERSION
    return {'image_ids': ids, 'labels': labels.tolist(), 'folds': folds.tolist(),
            'variant': variant, 'preprocessing_version': VERSION if variant == 'transformed' else 'original',
            'encoder': 'IN1K-vit.h.14-300e/target_encoder', 'encoder_dtype': 'float32',
            'pooling': 'patch_mean_blocks_29_32_final_norm',
            'input': 'RGB_bilinear_224_mean_std_0.5'}


def extract_fixed_features(paths, checkpoint, batch_size, device):
    """Same extraction as the recorded comparison: float32 on every device."""
    from ijepa_features import _load_target, _pool_last_four, _resolve_device
    from PIL import Image, ImageOps
    from torchvision.transforms import Compose, Resize, InterpolationMode, ToTensor, Normalize
    device = _resolve_device(device)
    model = _load_target(checkpoint).to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    transform = Compose([Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
                         ToTensor(), Normalize([.5] * 3, [.5] * 3)])
    features = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(transform(ImageOps.exif_transpose(image).convert('RGB')))
            pixels = torch.stack(images).to(device=device, dtype=torch.float32)
            features.append(_pool_last_four(model, pixels).cpu().numpy())
            print(f'Extracted {min(start + batch_size, len(paths))}/{len(paths)}', flush=True)
    return np.concatenate(features)


def load_probe_data(config, args):
    manifest = args.manifest or ROOT / config['manifest']
    rows, ids, labels, folds, paths = load_manifest(manifest, config['variant'], args.dataset_root)
    expected = cache_metadata(ids, labels, folds, config['variant'])
    cache = args.feature_cache or ROOT / config['feature_cache']
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(str(saved['metadata'])) != expected:
                raise ValueError('Feature cache does not match image order, split, or preprocessing')
            features = saved['features']
    else:
        torch.set_num_threads(6)
        features = extract_fixed_features(paths, args.checkpoint or ROOT / config['checkpoint'],
                                          config['encoder_batch_size'], config['device'])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, features=features, metadata=json.dumps(expected))
    if features.shape != (len(rows), 4, 1280) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError('Expected finite float32 features with shape [N, 4, 1280]')
    return rows, ids, labels, folds, features


def fixed_probe(config, args):
    rows, ids, labels, folds, features = load_probe_data(config, args)
    torch.set_num_threads(1)
    torch.manual_seed(config['seed'])
    x = torch.from_numpy(features.reshape(len(rows), -1)).double()
    y, fold_ids = torch.from_numpy(labels), torch.from_numpy(folds)
    logits = np.empty(len(rows), dtype=np.float64)
    output = args.output_dir or ROOT / config['output_dir']
    output.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        train, validation = fold_ids != fold, fold_ids == fold
        head = fit_model(x[train], y[train], learning_rate=config['learning_rate'],
                         epochs=config['epochs'], batch_size=config['batch_size'],
                         momentum=config['momentum'], l2_strength=config['l2_strength'],
                         seed=config['seed'], batch_norm=True)
        with torch.no_grad():
            logits[validation.numpy()] = head(x[validation]).squeeze(1).numpy()
    predictions = (logits > 0).astype(int)
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=['image_id', 'category', 'fold', 'actual', 'predicted', 'logit'])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow(dict(image_id=ids[i], category=row['category'], fold=int(folds[i]),
                                 actual=int(labels[i]), predicted=int(predictions[i]), logit=float(logits[i])))
    from evaluate_voting import summarize
    result = summarize(rows, labels, folds, predictions)
    result.update(epochs=config['epochs'], variant=config['variant'])
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    metadata = dict(config, prediction_kind='out_of_fold', encoder_frozen=True,
                    head='BatchNorm_fixed_fold_training_statistics_then_linear',
                    encoder_dtype='float32', probe_dtype='float64', pytorch=torch.__version__,
                    feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                    prediction_sha256=hashlib.sha256((output / 'predictions.csv').read_bytes()).hexdigest(),
                    final_test_evaluated=False)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def run_grid(config, args, grid):
    """Repeat the previous nine-setting sweep over all four probe heads."""
    _, _, labels, folds, features = load_probe_data(config, args)
    torch.set_num_threads(1)
    torch.manual_seed(config['seed'])
    best_matrices, best_settings = {}, {}
    trials = []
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
    output = args.output_dir or ROOT / 'JEPA/runs/sgd_grid'
    output.mkdir(parents=True, exist_ok=True)
    save_confusion_matrices(best_matrices, best_settings, output / 'confusion_matrices.png')
    result = dict(trials=trials, best_settings=best_settings,
                  confusion_matrices={name: cm.tolist() for name, cm in best_matrices.items()})
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=JEPA_DIR / 'configs/ijepa_linear_probe.yaml')
    parser.add_argument('--grid-search', action='store_true', help='Run the previous four-head SGD sweep')
    parser.add_argument('--variant', choices=['original', 'transformed'], default='original')
    parser.add_argument('--epochs', type=int, help='Override the configured training duration')
    parser.add_argument('--dataset-root', type=Path, help='Parent of the two original dataset folders')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--feature-cache', type=Path, help='Verified NPZ cache; created if absent')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    grid = config.pop('grid_search')
    if args.grid_search and (args.variant != 'original' or args.epochs is not None):
        parser.error('--grid-search uses original images and the configured epoch list')
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if config['epochs'] < 1:
        parser.error('epochs must be positive')
    config.update(mode='fixed_last4_bn', variant=args.variant,
                  feature_cache=f'JEPA/cache/{args.variant}_last4_float32.npz',
                  output_dir=f"JEPA/runs/{args.variant}_{config['epochs']}")
    if args.variant == 'transformed':
        config['manifest'] = 'JEPA/data/preprocessed/supervised_5fold.csv'
    if args.grid_search:
        run_grid(config, args, grid)
    else:
        fixed_probe(config, args)


if __name__ == '__main__':
    main()
