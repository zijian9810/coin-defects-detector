"""Train and validate four coin classifiers using frozen I-JEPA features."""
import csv
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ijepa_features import extract_features


JEPA_DIR = Path(__file__).resolve().parents[1]
ROOT = JEPA_DIR.parent


def read_split(manifest):
    """Read one image path, binary label, and validation fold for each coin."""
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    paths = [(manifest.parent / row["path"]).resolve() for row in rows]
    labels = [int(row["label"]) for row in rows]
    folds = [int(row["fold"]) for row in rows]
    return paths, torch.tensor(labels), torch.tensor(folds)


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


def main():
    config_path = JEPA_DIR / "configs/ijepa_linear_probe.yaml"
    config = yaml.safe_load(config_path.read_text())
    paths, labels, folds = read_split(ROOT / config["manifest"])

    features = extract_features(paths, ROOT / config["checkpoint"],
                                batch_size=config["encoder_batch_size"], device=config["device"])
    # Each coin has four vectors in block order 29, 30, 31, 32.
    layer32 = features[:, -1, :]
    last_four = features.flatten(start_dim=1)
    sgd = config["optimizer"]["SGD"]
    best_matrices = {}
    best_settings = {}
    for learning_rate in sgd["learning_rates"]:
        for epochs in sgd["epochs"]:
            matrices = evaluate_probes(
                layer32, last_four, labels, folds, learning_rate=learning_rate, epochs=epochs,
                batch_size=sgd["batch_size"], momentum=sgd["momentum"],
                l2_strength=sgd["l2_strength"], seed=config["seed"],
            )
            for name, counts in matrices.items():
                # The diagonal counts the coins classified correctly across all five folds.
                if name not in best_matrices or counts.trace() > best_matrices[name].trace():
                    best_matrices[name] = counts
                    best_settings[name] = (learning_rate, epochs)

    save_confusion_matrices(best_matrices, best_settings, ROOT / config["output"])


if __name__ == "__main__":
    main()
