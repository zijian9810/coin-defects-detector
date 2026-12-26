"""Train and compare the same four linear heads on frozen coin embeddings."""
import contextlib
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from coin_data.dataset import image_id, read_csv, write_csv
from coin_data.preprocess import MASKED_RGB_VERSION
from evaluation import evaluation

# The fixed probe and the grid use the same optimizer and shuffle order.
LEARNING_RATE = 0.01
EPOCHS = 40
SGD = dict(batch_size=32, momentum=0.0, l2_strength=1 / 704, seed=42)


def load_manifest(manifest, dataset_root=None):
    """Resolve original TIFFs in the same order as the development manifest."""
    rows = read_csv(manifest)
    ids = [image_id(r["path"]) for r in rows]
    if any(not identity.endswith(".tif") for identity in ids):
        raise ValueError("The probe expects a manifest of original .tif photographs")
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


def out_of_fold_logits(features, labels, folds, *, batch_norm=True, fit=fit_model, **settings):
    """Use shared features [N, D] or training-fold-specific features [5, N, D]."""
    x = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    y = torch.as_tensor(labels, device="cpu")
    fold_ids = torch.as_tensor(folds, device="cpu")
    if set(fold_ids.tolist()) != set(range(5)):
        raise ValueError("Expected five development folds numbered 0–4")
    if x.shape[:-1] not in ((len(y),), (5, len(y))):
        raise ValueError("Expected features for all images, optionally repeated per fold")
    logits = np.empty(len(y), dtype=np.float64)
    for fold in range(5):
        held = fold_ids == fold
        inputs = x[fold] if x.ndim == 3 else x
        head = fit(inputs[~held], y[~held], batch_norm=batch_norm, **settings)
        with torch.no_grad():
            logits[held.numpy()] = head(inputs[held]).squeeze(1).numpy()
    return logits


def probe_name(last_four, batch_norm, *, layer):
    blocks = "last4" if last_four else f"layer{layer}"
    return blocks + ("_bn" if batch_norm else "")


def fixed_probe(data, output, epochs, *, config, layer, method, last_four=True, batch_norm=True,
                predict=out_of_fold_logits):
    """Fit a probe at the fixed learning rate and save one held-out decision per image."""
    rows, ids, labels, folds, features = data
    inputs = features.reshape(len(rows), -1) if last_four else features[:, -1, :]
    name = probe_name(last_four, batch_norm, layer=layer)
    with single_thread():
        logits = predict(inputs, labels, folds, batch_norm=batch_norm,
                         learning_rate=LEARNING_RATE, epochs=epochs, **SGD)
    scored = [
        dict(image_id=identity, category=row["category"], fold=int(fold),
             actual=int(label), logit=float(logit))
        for identity, row, fold, label, logit in zip(ids, rows, folds, labels, logits, strict=True)
    ]
    run = dict(epochs=epochs, variant="original", preprocessing_version=MASKED_RGB_VERSION)
    result = evaluation.evaluate(scored, output, method=method, protocol="logit", metadata=run)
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


def compare_probes(data, output, epochs, *, config, layer, method, predict=out_of_fold_logits):
    """Vary only the encoder blocks and BatchNorm, using the same five folds."""
    summary = []
    for blocks, last_four in [(str(layer), False), (f"{layer - 3}-{layer}", True)]:
        for batch_norm in (False, True):
            folder = output / probe_name(last_four, batch_norm, layer=layer)
            result = fixed_probe(data, folder, epochs, last_four=last_four,
                                 batch_norm=batch_norm, config=config, layer=layer,
                                 method=method, predict=predict)
            summary.append(dict(blocks=blocks, batch_norm=batch_norm,
                                f1=result["f1"], auroc=result["auroc"]))
    write_csv(output / "comparison.csv", summary, lineterminator="\n")
    return summary
