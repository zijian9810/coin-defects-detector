"""PatchCore on RGB coins with black backgrounds, with or without rotation alignment."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from coin_data.dataset import load_dataset
from coin_data.preprocess import build_templates, original_rgb, prepare_rgb
from evaluation import evaluation
from evaluation.calibration import cross_fit
from experiments.utils import encoding

BACKBONE = "resnet18"
LAYERS = ("layer2", "layer3")
IMAGE_SIZE = 128
CORESET_RATIO = 0.001


def parse_args(argv=None):
    devices = ("auto", "cpu", "mps", "cuda")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dataset-root", type=Path)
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


def patchcore_batches(model, paths, templates, device, batch_size):
    """Yield bank embeddings in training mode or image scores in evaluation mode."""
    def preprocess(photo):
        size = (IMAGE_SIZE, IMAGE_SIZE)
        if templates is None:
            return original_rgb(photo, size=size), (0.0, None)
        pixels, _, face, angle, _ = prepare_rgb(photo, templates, size=size)
        return pixels, (angle, face)

    def forward_batch(x):
        output = model(x)
        return output if model.training else output.pred_score

    return encoding.encode_batches(
        paths, forward_batch, preprocess=preprocess, device=device, batch_size=batch_size,
        normalization=encoding.IMAGENET_NORMALIZATION,
    )


def fit_memory_bank(model, batches, image_count, device, coreset_device):
    """Collect good patches in order and keep a representative subset for scoring."""
    bank = None
    offset = 0
    for embeddings, metadata in batches:
        if bank is None:
            # Allocate once so concatenating batches never doubles peak memory.
            patches_per_image = len(embeddings) // len(metadata)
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


def score_validation(validation, batches):
    """Pair each image score with the corresponding manifest row and alignment."""
    scored = []
    for predictions, alignments in batches:
        start = len(scored)
        rows = validation[start:start + len(alignments)]
        scores = predictions.reshape(-1).tolist()
        for row, score, (angle, face) in zip(rows, scores, alignments, strict=True):
            scored.append(dict(
                image_id=row["image_id"], category=row["category"], actual=row["actual"],
                fold=row["fold"], anomaly_score=score, rotation_ccw_degrees=angle, face=face,
            ))
    if len(scored) != len(validation):
        raise ValueError("Expected one PatchCore score per validation image")
    return scored


def five_fold_metrics(scored):
    """Calibrate each fold on the other four, as in the kNN experiments."""
    actual = [row["actual"] for row in scored]
    scores = [row["anomaly_score"] for row in scored]
    folds = [row["fold"] for row in scored]
    predicted, _ = cross_fit(actual, scores, folds)
    return evaluation.metrics(actual, predicted, scores)


def main(argv=None):
    args = parse_args(argv)
    repo = args.repo_root.resolve()
    root = (args.dataset_root or repo).resolve()
    output = repo / "results/patchcore/local"
    if args.no_rotation:
        output = output / "no_rotation"
    output = (args.output_dir or output).resolve()
    train, validation = load_dataset(root, repo / "processed_data/supervised_5fold.csv")
    train_paths = [root / name for name in train]
    validation_paths = [root / row["image_id"] for row in validation]
    for path in validation_paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    print(f"Training: {len(train)} good; validation: {len(validation)}", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    templates = None if args.no_rotation else build_templates(root, train)
    device = encoding.resolve_device(args.device).type
    model = load_patchcore(device)
    coreset_device = args.coreset_device
    if coreset_device == "auto":
        coreset_device = "cuda" if device == "cuda" else "cpu"
    print(f"Feature extraction: {device}; coreset: {coreset_device}", flush=True)

    train_batches = patchcore_batches(model, train_paths, templates, device, args.batch_size)
    fit_memory_bank(model, train_batches, len(train), device, coreset_device)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.memory_bank.detach().cpu(), output / "memory_bank.pt")

    validation_batches = patchcore_batches(model, validation_paths, templates, device, args.batch_size)
    scored = score_validation(validation, validation_batches)
    result = evaluation.evaluate(
        scored, output, method="PatchCore (no rotation)" if args.no_rotation else "PatchCore",
        protocol="validation", threshold=args.threshold,
        metadata=dict(
            train_count=len(train), seed=args.seed, backbone=BACKBONE, layers=list(LAYERS),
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
