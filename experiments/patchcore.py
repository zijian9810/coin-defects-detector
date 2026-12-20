"""PatchCore on RGB coins with black backgrounds, with or without rotation alignment."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from coin_data.cache import DEFAULT_CACHE, prepare
from coin_data.dataset import load_dataset
from evaluation import evaluation
from evaluation.calibration import fit_fold_thresholds, fit_validation_threshold
from experiments.utils import encoding
from experiments.utils.reporting import save_report

BACKBONE = "resnet18"
LAYERS = ("layer2", "layer3")
IMAGE_SIZE = 128
CORESET_RATIO = 0.001


def parse_args(argv=None):
    devices = ("auto", "cpu", "mps", "cuda")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=devices, default="auto")
    parser.add_argument("--coreset-device", choices=devices, default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-rotation", action="store_true",
                        help="Keep the photographed orientation for reference and validation coins")
    parser.add_argument("--threshold", type=float, help="Defaults to the best F1 on validation")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def load_patchcore(device):
    """Let Anomalib load the pretrained backbone for its memory bank."""
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    model = PatchcoreModel(
        backbone=BACKBONE, layers=LAYERS, pre_trained=True, num_neighbors=9
    ).to(device)
    # Anomalib returns patch embeddings in training mode. Keep the backbone frozen.
    model.requires_grad_(False)
    model.train()
    model.feature_extractor.eval()
    return model


def patchcore_batches(model, images, device, batch_size):
    """Yield bank embeddings in training mode or image scores in evaluation mode."""
    def forward_batch(x):
        output = model(x)
        return output if model.training else output.pred_score

    return encoding.encode_batches(
        images, forward_batch, device=device, batch_size=batch_size,
        normalization=encoding.IMAGENET_NORMALIZATION,
    )


def fit_memory_bank(model, batches, image_count, device, coreset_device):
    """Collect good patches in order and keep a representative subset for scoring."""
    bank = None
    offset = 0
    for embeddings, batch_count in batches:
        if bank is None:
            # Allocate once so concatenating batches never doubles peak memory.
            patches_per_image = len(embeddings) // batch_count
            shape = (image_count * patches_per_image, embeddings.shape[1])
            bank = torch.empty(shape, dtype=embeddings.dtype)
        end = offset + len(embeddings)
        bank[offset:end] = embeddings
        offset = end
    assert bank is not None and offset == len(bank)

    print(f"Selecting {CORESET_RATIO:.1%} coreset from {len(bank):,} patches", flush=True)
    with torch.no_grad():
        model.to(coreset_device)
        bank = bank.to(coreset_device)
        model.subsample_embedding(embedding=bank, sampling_ratio=CORESET_RATIO)
        del bank
        model.to(device).eval()


def report_validation(rows, output, *, method="PatchCore", threshold=None, metadata=None):
    """Save PatchCore's single-cutoff report using a supplied or fitted threshold."""
    actual = np.array([row["actual"] for row in rows])
    scores = np.array([row["anomaly_score"] for row in rows], dtype=float)
    if not rows or not np.isfinite(scores).all() or not np.isin(actual, [0, 1]).all():
        raise ValueError("Expected a binary label and a finite score for each coin")

    cutoff = fit_validation_threshold(actual, scores) if threshold is None else threshold
    if not np.isfinite(cutoff):
        raise ValueError("Expected a finite cutoff")
    decisions = [dict(row, predicted=int(score >= cutoff)) for row, score in zip(rows, scores, strict=True)]
    details = dict(metadata or {})
    details.update(threshold=float(cutoff), decision_rule="anomaly_score >= threshold",
                   threshold_selection="best_f1_on_validation" if threshold is None else "user_supplied",
                   validation_count=len(rows), validation_good=int((actual == 0).sum()),
                   validation_defective=int(actual.sum()))
    return save_report(decisions, output, method=method, metadata=details)


def five_fold_metrics(scored):
    """Apply each fold's held-out cutoff for the README comparison."""
    actual = [row["actual"] for row in scored]
    scores = np.array([row["anomaly_score"] for row in scored], dtype=float)
    folds = [row["fold"] for row in scored]
    cutoffs = fit_fold_thresholds(actual, scores, folds)
    predicted = (scores >= cutoffs).astype(int)
    return evaluation.evaluate(actual, predicted, scores)


def main(argv=None):
    args = parse_args(argv)
    repo = args.repo_root.resolve()
    root = (args.dataset_root or repo).resolve()
    output = repo / DEFAULT_CACHE / "patchcore"
    if args.no_rotation:
        output = output / "no_rotation"
    output = (args.output_dir or output).resolve()
    train, validation = load_dataset(root, repo / "processed_data/supervised_5fold.csv")
    n = len(train)
    print(f"Training: {n} good; validation: {len(validation)}", flush=True)
    orientation = "original" if args.no_rotation else "aligned"
    prepared = prepare(root, train, validation, args.cache_dir or repo / DEFAULT_CACHE,
                       orientation=orientation, size=IMAGE_SIZE)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = encoding.resolve_device(args.device).type
    model = load_patchcore(device)
    coreset_device = args.coreset_device
    if coreset_device == "auto":
        coreset_device = "cuda" if device == "cuda" else "cpu"
    print(f"Feature extraction: {device}; coreset: {coreset_device}", flush=True)

    train_batches = patchcore_batches(model, prepared.images[:n], device, args.batch_size)
    fit_memory_bank(model, train_batches, n, device, coreset_device)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.memory_bank.detach().cpu(), output / "memory_bank.pt")

    validation_batches = patchcore_batches(model, prepared.images[n:], device, args.batch_size)
    scores = torch.cat([batch.reshape(-1) for batch, _ in validation_batches])
    scored = encoding.score_rows(validation, prepared.index[n:], scores)
    result = report_validation(
        scored, output, method="PatchCore (no rotation)" if args.no_rotation else "PatchCore",
        threshold=args.threshold,
        metadata=dict(
            train_count=n, seed=args.seed, backbone=BACKBONE, layers=list(LAYERS),
            image_size=IMAGE_SIZE, coreset_sampling_ratio=CORESET_RATIO,
            coreset_patches=len(model.memory_bank),
            preprocessing="masked_RGB_resize_normalization" if args.no_rotation
            else "masked_RGB_rotation_resize_normalization",
        ),
    )
    print(json.dumps(result, indent=2), flush=True)
    if args.threshold is None:
        held_out = five_fold_metrics(scored)
        print(f"Five-fold F1 {held_out['f1']:.2%}, AUROC {held_out['auroc']:.2%}")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
