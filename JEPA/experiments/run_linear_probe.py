"""Compare two classifier heads and two frozen I-JEPA representations on fixed folds."""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml
from torch import nn

from ijepa_features import extract_features


METHOD_DIR = Path(__file__).resolve().parents[1]
ROOT = METHOD_DIR.parent


def read_split(manifest):
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    paths = [(manifest.parent / row["path"]).resolve() for row in rows]
    labels = np.array([int(row["label"]) for row in rows])
    folds = np.array([int(row["fold"]) for row in rows])
    if Counter(folds) != {fold: 176 for fold in range(5)}:
        raise ValueError("Expected the existing five-fold split with 176 coins per fold.")
    if set(labels) != {0, 1} or len(set(paths)) != len(paths):
        raise ValueError("Expected unique coin images with binary good/defective labels.")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image listed in {manifest} is missing: {path}")
    return paths, labels, folds


def fit_probe(train_features, train_labels, *, C, max_iter, batch_norm=False):
    """Fit a binary classifier on one training fold combination."""
    width = train_features.shape[1]
    linear = nn.Linear(width, 1, dtype=train_features.dtype)
    nn.init.zeros_(linear.weight)
    nn.init.zeros_(linear.bias)
    probe = linear
    if batch_norm:
        # Each training fold is one full batch. Calibrate its statistics once
        # before L-BFGS repeats its closure. Scale and shift still learn in eval mode.
        norm = nn.BatchNorm1d(width, momentum=1.0, dtype=train_features.dtype)
        with torch.no_grad():
            norm(train_features)
        probe = nn.Sequential(norm, linear).eval()
    weights = [p for name, p in probe.named_parameters() if name.endswith("weight")]
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=max_iter, line_search_fn="strong_wolfe")
    binary_loss = nn.BCEWithLogitsLoss()
    targets = train_labels.to(train_features.dtype)

    def closure():
        # L-BFGS calls this function to evaluate candidate weights.
        optimizer.zero_grad()
        logits = probe(train_features).squeeze(1)
        # With mean loss, divide the L2 penalty by the training sample count.
        weight_penalty = sum(weight.square().sum() for weight in weights)
        loss = binary_loss(logits, targets) + weight_penalty / (2 * C * len(targets))
        loss.backward()
        return loss

    optimizer.step(closure)
    return probe.eval()


def evaluate_probes(layer32_features, last4_features, labels, folds, *, C=1.0, max_iter=1000):
    """Return pooled confusion matrices in (good, defective) class order."""
    labels = torch.as_tensor(labels, device="cpu")
    folds = torch.as_tensor(folds, device="cpu")
    if labels.ndim != 1 or folds.shape != labels.shape:
        raise ValueError("Supply one binary label and one fold ID per image.")
    if labels.unique().tolist() != [0, 1]:
        raise ValueError("Labels must contain both 0 (good) and 1 (defective).")
    if folds.unique().tolist() != list(range(5)):
        raise ValueError("The supervised split must include folds 0 through 4.")
    if C <= 0 or max_iter < 1:
        raise ValueError("C and max_iter must be positive.")
    labels = labels.long()

    matrices = {}
    for name, features in (("layer32", layer32_features), ("last4", last4_features)):
        features = torch.as_tensor(features, dtype=torch.float64, device="cpu")
        if features.ndim != 2 or features.shape[0] != labels.numel():
            raise ValueError(f"{name} must contain one feature vector per image.")
        if not torch.isfinite(features).all():
            raise ValueError(f"{name} features contain non-finite values.")

        for batch_norm in (False, True):
            counts = torch.zeros((2, 2), dtype=torch.int64)
            for held_out_fold in range(5):
                held_out = folds == held_out_fold
                probe = fit_probe(features[~held_out], labels[~held_out],
                                  C=C, max_iter=max_iter, batch_norm=batch_norm)
                with torch.no_grad():
                    predicted = (probe(features[held_out]).squeeze(1) > 0).long()
                # Encode (actual, predicted) as 0=TN, 1=FP, 2=FN, 3=TP.
                cells = 2 * labels[held_out] + predicted
                counts += torch.bincount(cells, minlength=4).reshape(2, 2)
            key = f"{name}_bn" if batch_norm else name
            matrices[key] = counts.numpy()
    return matrices


def save_confusion_matrices(matrices, output_path):
    """Draw one matrix per head and representation, all on the same color scale."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.2, 8.4), layout="constrained")
    axes = figure.subplots(2, 2)
    scale_max = max(counts.max() for counts in matrices.values())
    tick_labels = ["Good", "Defective"]
    panels = [
        ("layer32", "Layer 32 · Linear"), ("last4", "Last four layers · Linear"),
        ("layer32_bn", "Layer 32 · BatchNorm + Linear"), ("last4_bn", "Last four layers · BatchNorm + Linear"),
    ]
    for ax, (name, title) in zip(axes.flat, panels):
        counts = matrices[name]
        accuracy = counts.trace() / counts.sum()
        heatmap = ax.imshow(counts, cmap="Blues", vmin=0, vmax=scale_max)
        ax.set_xticks([0, 1], labels=tick_labels)
        ax.set_yticks([0, 1], labels=tick_labels)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
        ax.set_title(f"{title}\nValidation accuracy {accuracy:.1%}", pad=12)
        for (row, column), count in np.ndenumerate(counts):
            color = "white" if heatmap.norm(count) > 0.57 else "#132537"
            ax.text(column, row, str(count), ha="center", va="center",
                    fontsize=20, fontweight="bold", color=color)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".png", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        figure.savefig(temp_path, format="png", dpi=180)
        os.replace(temp_path, output_path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=METHOD_DIR / "configs/ijepa_linear_probe.yaml")
    parser.add_argument("--manifest", type=Path, help="Path to the existing supervised_5fold.csv")
    parser.add_argument("--checkpoint", type=Path, help="Meta's original ViT-H/14 training checkpoint")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    paths, labels, folds = read_split(args.manifest or ROOT / config["manifest"])
    print(f"Validated {len(paths)} images across five folds.", flush=True)
    features = extract_features(
        paths, args.checkpoint or ROOT / config["checkpoint"],
        batch_size=config["batch_size"], device=args.device or config["device"],
    )
    # The middle axis holds pooled blocks 29, 30, 31, 32 in that order.
    matrices = evaluate_probes(features[:, -1, :], features.flatten(1), labels, folds, **config["probe"])
    for name, counts in matrices.items():
        if not np.array_equal(counts.sum(axis=1), np.bincount(labels, minlength=2)):
            raise RuntimeError(f"{name} did not score every held-out coin exactly once.")
        print(f"{name}: {counts.tolist()} | {counts.trace()}/{counts.sum()} correct", flush=True)
    output = ROOT / config["output"]
    save_confusion_matrices(matrices, output)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
