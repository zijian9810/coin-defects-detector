"""Average paired, held-out probabilities from two 40-epoch coin probes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]


def summarize(rows, actual, folds, predicted):
    def matrix(mask):
        return np.bincount(2 * actual[mask] + predicted[mask], minlength=4).reshape(2, 2).tolist()

    counts = np.array(matrix(np.ones(len(rows), dtype=bool)))
    categories = np.array([r['category'] for r in rows])
    return {
        'confusion_matrix': counts.tolist(), 'class_order': ['good', 'defective'],
        'matrix_axes': 'rows=actual, columns=predicted', 'total': len(rows),
        'false_positive_rate': float(counts[0, 1] / counts[0].sum()) if counts[0].sum() else None,
        'recall': float(counts[1, 1] / counts[1].sum()) if counts[1].sum() else None,
        'errors': int(counts[0, 1] + counts[1, 0]),
        'per_fold': {str(f): matrix(folds == f) for f in sorted(set(folds))},
        'per_category': {str(c): {'total': int((categories == c).sum()),
                                'misclassified': int(((actual != predicted) & (categories == c)).sum())}
                         for c in sorted(set(categories))},
        'final_test_evaluated': False,
    }


def load_expert(directory, variant):
    metadata = json.loads((directory / 'metadata.json').read_text())
    if (metadata.get('epochs') != 40 or metadata.get('variant') != variant
            or metadata.get('prediction_kind') != 'out_of_fold'
            or metadata.get('encoder_frozen') is not True
            or metadata.get('mode') != 'fixed_last4_bn'
            or metadata.get('learning_rate') != .01):
        raise ValueError(f'{variant}: expected a frozen last-four + BN probe at lr .01, 40 epochs, OOF')
    path = directory / 'predictions.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['prediction_sha256']:
        raise ValueError(f'{variant}: predictions differ from their recorded checksum')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {r['image_id']: r for r in rows}
    if len(indexed) != len(rows) or not rows:
        raise ValueError(f'{variant}: empty predictions or duplicate image IDs')
    for row in rows:
        logit = float(row['logit'])
        if (not np.isfinite(logit) or int(row['actual']) not in [0, 1]
                or int(row['fold']) not in range(5)
                or int(row['predicted']) != int(logit > 0)):
            raise ValueError(f'{variant}: invalid prediction record')
    return rows, indexed, metadata


def save_confusion_matrices(matrices, output):
    """Write exactly the original, transformed and voting 40-epoch panels."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 4.7), layout='constrained', facecolor='white')
    axes = figure.subplots(1, 3)
    titles = ['Original images · 40 epochs', 'Transformed images · 40 epochs',
              'Simple voting · 40-epoch models']
    maximum = max(np.max(matrix) for matrix in matrices)
    for ax, counts, title in zip(axes, matrices, titles):
        ax.imshow(counts, cmap='Blues', vmin=0, vmax=maximum)
        ax.set_title(title, fontsize=13, pad=14)
        ax.set_xticks([0, 1], labels=['Good', 'Defective'])
        ax.set_yticks([0, 1], labels=['Good', 'Defective'])
        ax.set_xlabel('Predicted class')
        ax.set_ylabel('Actual class')
        ax.tick_params(length=0)
        for row in range(2):
            for column in range(2):
                count = counts[row, column]
                ax.text(column, row, str(count), ha='center', va='center', fontsize=23,
                        color='white' if count > maximum / 2 else '#172B4D')
    figure.suptitle('Frozen I-JEPA · Last four blocks + BatchNorm + linear · LR 0.01\n'
                    'Five-fold development predictions: 880 coins', fontsize=14)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def evaluate(original_dir, transformed_dir, output, figure_path=None):
    rows, originals, original_meta = load_expert(original_dir, 'original')
    _, transformed, transformed_meta = load_expert(transformed_dir, 'transformed')
    if originals.keys() != transformed.keys():
        raise ValueError('The two experts must predict the same coin IDs')
    for key in ['seed', 'batch_size', 'momentum', 'l2_strength', 'encoder_dtype', 'probe_dtype', 'head']:
        if original_meta[key] != transformed_meta[key]:
            raise ValueError(f'Experts disagree on training setting: {key}')
    paired = [transformed[r['image_id']] for r in rows]
    for a, b in zip(rows, paired):
        if any(a[k] != b[k] for k in ['category', 'fold', 'actual']):
            raise ValueError(f'Mismatched category, label, or held-out fold: {a["image_id"]}')
    actual = np.array([int(r['actual']) for r in rows])
    folds = np.array([int(r['fold']) for r in rows])
    probabilities = expit(np.array([[float(a['logit']), float(b['logit'])]
                                   for a, b in zip(rows, paired)]))
    average = probabilities.mean(axis=1)
    predicted = (average > .5).astype(int)
    result = summarize(rows, actual, folds, predicted)
    result.update(epochs=40, method='mean of two uncalibrated sigmoid probabilities; defective if > 0.5')
    if figure_path is not None:
        original_predictions = np.array([int(r['predicted']) for r in rows])
        transformed_predictions = np.array([int(r['predicted']) for r in paired])
        matrices = [np.bincount(2 * actual + predictions, minlength=4).reshape(2, 2)
                    for predictions in [original_predictions, transformed_predictions, predicted]]
        save_confusion_matrices(matrices, figure_path)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=['image_id', 'category', 'fold', 'actual',
            'original_p_defective', 'transformed_p_defective', 'mean_p_defective', 'predicted'])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**{k: row[k] for k in ['image_id', 'category', 'fold', 'actual']},
                             'original_p_defective': float(probabilities[i, 0]),
                             'transformed_p_defective': float(probabilities[i, 1]),
                             'mean_p_defective': float(average[i]), 'predicted': int(predicted[i])})
    (output / 'metadata.json').write_text(json.dumps({
        'epochs': 40, 'prediction_kind': 'paired_out_of_fold',
        'source_prediction_sha256': {v: m['prediction_sha256'] for v, m in
                                     [('original', original_meta), ('transformed', transformed_meta)]},
        'threshold': .5, 'tie_class': 'good', 'weights': [.5, .5],
        'final_test_evaluated': False}, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'JEPA/configs/ijepa_linear_probe.yaml')
    parser.add_argument('--original', type=Path)
    parser.add_argument('--transformed', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--figure', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())['voting']
    evaluate(args.original or ROOT / config['original'],
             args.transformed or ROOT / config['transformed'],
             args.output_dir or ROOT / config['output_dir'],
             args.figure or ROOT / config['figure'])


if __name__ == '__main__':
    main()
