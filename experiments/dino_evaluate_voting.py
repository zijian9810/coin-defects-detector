"""Average the held-out probabilities of two frozen-DINO linear probes (original vs transformed images).

Each probe folder must contain predictions.csv with the columns
image_id, category, fold, actual (0 = good, 1 = defective) and logit.
The files are used as given: nothing is checked, and the two probes are paired by image_id.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = ROOT / '.coin-cache/dino_voting'
DEFAULT_TITLE = 'Frozen DINO ViT-B/16 · Last four blocks + BatchNorm + linear · LR 0.01'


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


def load_predictions(directory):
    with (directory / 'predictions.csv').open(newline='') as stream:
        return {row['image_id']: row for row in csv.DictReader(stream)}


def save_confusion_matrices(matrices, output, title, epochs):
    """Write the original, transformed and voting panels on one shared color scale."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 4.7), layout='constrained', facecolor='white')
    axes = figure.subplots(1, 3)
    panel_titles = [f'Original images · {epochs} epochs', f'Transformed images · {epochs} epochs',
                    f'Simple voting · {epochs}-epoch models']
    maximum = max(np.max(matrix) for matrix in matrices)
    for ax, counts, panel_title in zip(axes, matrices, panel_titles):
        ax.imshow(counts, cmap='Blues', vmin=0, vmax=maximum)
        ax.set_title(panel_title, fontsize=13, pad=14)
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
    figure.suptitle(f'{title}\nFive-fold development predictions: {matrices[0].sum()} coins', fontsize=14)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


def evaluate(original_dir, transformed_dir, output, figure_path=None, epochs=40, title=DEFAULT_TITLE):
    originals, transformed = load_predictions(original_dir), load_predictions(transformed_dir)
    rows = list(originals.values())
    paired = [transformed[row['image_id']] for row in rows]
    actual = np.array([int(row['actual']) for row in rows])
    folds = np.array([int(row['fold']) for row in rows])
    logits = np.array([[float(a['logit']), float(b['logit'])] for a, b in zip(rows, paired)])
    probabilities = expit(logits)
    average = probabilities.mean(axis=1)
    predicted = (average > .5).astype(int)  # a tie at exactly 0.5 counts as good
    result = summarize(rows, actual, folds, predicted)
    result['method'] = 'mean of two uncalibrated sigmoid probabilities; defective if > 0.5'
    if figure_path is not None:
        matrices = [np.bincount(2 * actual + p, minlength=4).reshape(2, 2)
                    for p in [(logits[:, 0] > 0).astype(int), (logits[:, 1] > 0).astype(int), predicted]]
        save_confusion_matrices(matrices, figure_path, title, epochs)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, lineterminator='\n', fieldnames=[
            'image_id', 'category', 'fold', 'actual',
            'original_p_defective', 'transformed_p_defective', 'mean_p_defective', 'predicted'])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**{k: row[k] for k in ['image_id', 'category', 'fold', 'actual']},
                             'original_p_defective': float(probabilities[i, 0]),
                             'transformed_p_defective': float(probabilities[i, 1]),
                             'mean_p_defective': float(average[i]), 'predicted': int(predicted[i])})
    # Record exactly which prediction files were combined (hashed now, not compared with anything).
    (output / 'metadata.json').write_text(json.dumps({
        'source_prediction_sha256': {
            'original': hashlib.sha256((original_dir / 'predictions.csv').read_bytes()).hexdigest(),
            'transformed': hashlib.sha256((transformed_dir / 'predictions.csv').read_bytes()).hexdigest()},
        'threshold': .5, 'tie_class': 'good', 'weights': [.5, .5]}, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result


def locations(config, mode):
    """Return the folder that holds the caches and run records, and the default figure path."""
    if mode == 'smoke':
        work = WORK_DIR / 'runs/smoke' / f"seed{config['seed']}_x{config['smoke_coins']}"
        return work, work / 'confusion_matrices.png'
    return WORK_DIR, ROOT / 'results/dino/dino_sgd/confusion_matrices.png'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/dino_linear_probe.yaml')
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full',
                        help='smoke reads and writes the folders of the smoke run made by dino_linear_probe.py')
    parser.add_argument('--epochs', type=int,
                        help='selects the default run folders (<work folder>/runs/<variant>_<epochs>) and '
                             'labels the panels (default: the configured epochs)')
    parser.add_argument('--original', type=Path)
    parser.add_argument('--transformed', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--figure', type=Path)
    parser.add_argument('--title', default=DEFAULT_TITLE, help='first line of the figure title')
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    epochs = args.epochs or config['epochs']
    work, figure = locations(config, args.mode)
    runs = work / 'runs'
    evaluate(args.original or runs / f'original_{epochs}',
             args.transformed or runs / f'transformed_{epochs}',
             args.output_dir or runs / f'voting_{epochs}',
             args.figure or figure, epochs, args.title)


if __name__ == '__main__':
    main()
