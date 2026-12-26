"""Run the paired Original and Quadratic experiments on the published development split."""
import json
import random
from functools import cached_property
from importlib.util import find_spec
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import torch
from PIL import Image

from coin_data.cache import prepare
from coin_data.dataset import FAMILIES, MANIFEST, MANUFACTURING, load_dataset, write_csv
from coin_data.illumination import fit_reference
from coin_data.preprocess import REFERENCE_COINS
from evaluation import evaluation
from experiments import dino_linear_probe, dino_patch_knn, patchcore, resnet18_global_knn
from experiments.utils import dino_features, encoding, linear_probe

# Keep the original dino_linear key so its saved Last 4 + BN results remain usable.
PROBES = {
    "dino_final": dict(last_four=False, batch_norm=False),
    "dino_final_bn": dict(last_four=False, batch_norm=True),
    "dino_last4": dict(last_four=True, batch_norm=False),
    "dino_linear": dict(last_four=True, batch_norm=True),
}
MODELS = {
    "dino_final": "DINO Final",
    "dino_final_bn": "DINO Final + BN",
    "dino_last4": "DINO Last 4",
    "dino_linear": "DINO Last 4 + BN",
    "dino_knn": "DINO Patch kNN",
    "resnet18": "ResNet-18 Global kNN",
    "patchcore": "PatchCore",
}
CONDITIONS = ("Original", "Quadratic")
REGIONS = {"background": "Background", "full": "Full image", "coin": "Coin only"}


def run_dir(output, model, condition, *, region="coin"):
    """Return the same per-model folder for prediction writers and report readers."""
    if region not in REGIONS:
        raise ValueError(f"Unknown study region: {region}")
    if model not in MODELS or condition not in CONDITIONS:
        raise ValueError(f"Unknown experiment: {model}, {condition}")
    return Path(output) / model / f"{region}_{condition.lower()}"


def sample_split(reference, development, *, per_source, per_group, seed):
    """Sample good references by source and development images by fold, source and label."""
    # At 128 px PatchCore retains floor(0.001 * 256 * n) vectors for nine neighbors.
    if per_source < 18 or per_group < 1:
        raise ValueError("Choose at least 18 references per source and 1 image per development group")

    templates = {f"{MANUFACTURING}/train/good/{name}" for name, _ in REFERENCE_COINS}
    if not templates.issubset(reference):
        raise ValueError("Missing a required alignment template in the reference bank")

    bank = set(templates)
    rng = random.Random(seed)
    for family in FAMILIES:
        ids = [name for name in reference if name.startswith(family + "/")]
        available = [name for name in ids if name not in templates]
        if per_source > len(ids):
            raise ValueError(f"Only {len(ids)} references available in {family}")
        bank.update(rng.sample(available, per_source - len(templates.intersection(ids))))

    # Use a separate stream so changing the bank size leaves the held-out images fixed.
    rng = random.Random(seed + 1)
    selected = set()
    for fold in range(5):
        for family in FAMILIES:
            for label in (0, 1):
                ids = [row["image_id"] for row in development
                       if row["fold"] == fold and row["actual"] == label
                       and row["image_id"].startswith(family + "/")]
                if per_group > len(ids):
                    raise ValueError(f"Only {len(ids)} images in fold {fold}, {family}, label {label}")
                selected.update(rng.sample(ids, per_group))

    # Preserve the original order for deterministic nearest-neighbor tie breaking.
    return ([name for name in reference if name in bank],
            [row for row in development if row["image_id"] in selected])


def save_split(folder, reference, development):
    """Save portable IDs and the exact development manifest used by the linear probe."""
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "reference.csv", [dict(path=name) for name in reference])
    manifest = folder / "supervised_5fold.csv"
    rows = [dict(path=row["image_id"], label=row["actual"], category=row["category"], fold=row["fold"])
            for row in development]
    write_csv(manifest, rows)
    return manifest


def _targets(root, ids):
    """Fit one background target per source, using only the supplied training IDs."""
    def photos(family):
        for name in ids:
            if name.startswith(family + "/"):
                with Image.open(root / name) as image:
                    yield image.convert("RGB")

    return {family: fit_reference(photos(family), "quadratic") for family in FAMILIES}


class Study:
    """Compare the exterior, full image and masked coin on one shared split."""

    def __init__(self, data, cache, output, *, mode="full", per_source=32, per_group=4,
                 sample_seed=42, device="auto"):
        if mode not in ("smoke", "full"):
            raise ValueError("Expected mode 'smoke' or 'full'")
        self.mode = mode
        self.data, self.cache, self.output = map(Path, (data, cache, output))
        self.device = encoding.resolve_device(device).type
        self.reference, self.dev = load_dataset(self.data)
        folds = [row["fold"] for row in self.dev]
        counts = [folds.count(k) for k in range(5)]
        if len(self.reference) != 4243 or len(self.dev) != 880 or counts != [176] * 5:
            raise ValueError("Expected 4,243 good references and five development folds of 176 coins")
        self.manifest = MANIFEST
        self.sample_seed = None
        if mode == "smoke":
            self.reference, self.dev = sample_split(
                self.reference, self.dev, per_source=per_source, per_group=per_group, seed=sample_seed
            )
            self.sample_seed = sample_seed
            tag = f"bank{per_source}-group{per_group}-seed{sample_seed}"
            self.output = self.cache / "smoke" / tag
            self.manifest = save_split(self.output, self.reference, self.dev)

        # As in the DINO benchmark, only notebook summaries belong in results/.
        self.predictions = self.cache / "illumination_correction" / "full" if mode == "full" else self.output
        weights = self.data / "pretrained"
        self.dino = weights / dino_features.DEFAULT_CHECKPOINT.name
        self.resnet = weights / resnet18_global_knn.CHECKPOINT

    def requirements(self):
        """Check local files and optional packages without loading model weights."""
        checks = {
            "DINOv1": self.dino.is_file(),
            "ResNet-18 kNN": self.resnet.is_file(),
            "PatchCore packages": all(find_spec(pkg) is not None for pkg in ("anomalib", "timm")),
        }
        return pd.Series(checks, name="Available").to_frame()

    def split_table(self):
        """Show the active split, including the sample sizes used for calibration."""
        frame = pd.DataFrame(self.dev)
        counts = pd.crosstab(frame.fold, frame.actual).rename(columns={0: "Good", 1: "Defective"})
        counts["Total"] = counts.sum(axis=1)
        counts.loc["Total"] = counts.sum()
        counts.columns.name = None
        print(f"{self.mode} · reference bank: {len(self.reference):,} good coins")
        return counts

    @cached_property
    def _fold_targets(self):
        """All probes share the same training images within each fold."""
        targets = []
        for fold in range(5):
            training = [row["image_id"] for row in self.dev if row["fold"] != fold]
            targets.append(_targets(self.data, training))
        return targets

    def _probe(self, corrected, region, cache, *, last_four, batch_norm):
        """Select block 12 or concatenate blocks 9–12 from the same frozen features."""
        targets = self._fold_targets if corrected else []
        matrices = []
        for target in targets or [None]:
            data, _ = dino_linear_probe.load_probe_data(
                self.data, self.dino, cache, self.manifest, self.device, 4, "shared",
                quadratic_targets=target, region=region,
            )
            _, ids, labels, folds, features = data
            if ids != [row["image_id"] for row in self.dev]:
                raise ValueError("DINO features and development rows have different image orders")
            matrices.append(features.reshape(len(ids), -1) if last_four else features[:, -1, :])

        inputs = np.stack(matrices) if corrected else matrices[0]
        with linear_probe.single_thread():
            logits = linear_probe.out_of_fold_logits(
                inputs, labels, folds, batch_norm=batch_norm, epochs=linear_probe.EPOCHS,
                learning_rate=linear_probe.LEARNING_RATE, **linear_probe.SGD,
            )
        rows = [dict(row, logit=float(z)) for row, z in zip(self.dev, logits, strict=True)]
        return rows, dict(targets_by_fold=targets, epochs=linear_probe.EPOCHS, image_size=224,
                          last_four=last_four, batch_norm=batch_norm)

    def _patchcore(self, images):
        """Build a fresh memory bank for each condition with the same sampling seed."""
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        device = self.device
        model = patchcore.load_patchcore(device)
        n = len(self.reference)
        batches = patchcore.patchcore_batches(model, images[:n], device, 8)
        patchcore.fit_memory_bank(model, batches, n, device, "cuda" if device == "cuda" else "cpu")
        queries = patchcore.patchcore_batches(model, images[n:], device, 8)
        return torch.cat([scores.reshape(-1) for scores, _ in queries]).numpy()

    def _detector(self, model, condition, region, cache):
        target = _targets(self.data, self.reference) if condition == "Quadratic" else None
        size = patchcore.IMAGE_SIZE if model == "patchcore" else 224
        orientation = "aligned" if region == "coin" else "original"
        prepared = prepare(self.data, self.reference, self.dev, cache,
                           orientation=orientation, size=size, quadratic_targets=target, region=region)
        n = len(self.reference)
        faces = np.array([row["face"] for row in prepared.index]) if region == "coin" else None
        folder = cache / "matches"
        folder.mkdir(parents=True, exist_ok=True)
        if model == "dino_knn":
            features, _ = dino_patch_knn.patch_features(prepared, self.dino, cache, self.device, 12)
            scores = dino_patch_knn.score(features, faces, n, masks=prepared.masks, output_dir=folder)
        elif model == "resnet18":
            features, _ = resnet18_global_knn.global_features(prepared, self.resnet, cache, self.device, 12)
            scores = resnet18_global_knn.score(features, faces, n, output_dir=folder)
        else:
            scores = self._patchcore(prepared.images)
        rows = evaluation.score_rows(self.dev, prepared.index[n:], scores)
        return rows, dict(bank_targets=target, train_count=n, image_size=size)

    def original_coin_probe(self, model):
        """Use the archived full-split baseline when available, or fit it on a fresh checkout."""
        if model not in PROBES:
            raise ValueError("Expected a DINO linear probe")
        directory = run_dir(self.predictions, model, "Original", region="coin")
        if self.mode != "full" or not (directory / "results.json").is_file():
            return self.run(model, "Original", region="coin")

        info = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        rows = pd.read_csv(directory / "predictions.csv")
        expected = pd.DataFrame(self.dev)
        if (info["method"] != MODELS[model] or info["condition"] != "Original"
                or not rows[expected.columns].equals(expected)):
            raise ValueError(f"Original coin predictions do not match this study: {model}")
        return self._result_table(info, "Original")

    def run(self, model, condition, *, region="coin"):
        """Train a fresh head or score a fresh detector on the selected split."""
        destination = run_dir(self.predictions, model, condition, region=region)
        if model != "patchcore":
            checkpoint = self.resnet if model == "resnet18" else self.dino
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing {checkpoint}. See docs/experiments.md for weights.")
        elif not self.requirements().loc["PatchCore packages", "Available"]:
            raise ImportError("PatchCore requires anomalib and timm. See docs/experiments.md for setup.")

        runs = self.cache / "illumination_correction" / "runs" / self.mode
        runs.mkdir(parents=True, exist_ok=True)
        if model in PROBES:
            # The encoder cache checks the input IDs, fold targets and checkpoint.
            cache = runs / "dino_probes" / f"{region}_{condition.lower()}"
            rows, info = self._probe(condition == "Quadratic", region, cache, **PROBES[model])
            protocol = "logit"
        else:
            cache = Path(mkdtemp(prefix=f"{model}-{region}-{condition}-", dir=runs))
            rows, info = self._detector(model, condition, region, cache)
            protocol = "cross_fit"

        info.update(rotation=region == "coin" and model not in PROBES,
                    face_filter=region == "coin" and model in ("dino_knn", "resnet18"))
        info.update(mode=self.mode, sample_seed=self.sample_seed, region=region, condition=condition)
        result = evaluation.evaluate(
            rows, destination, method=MODELS[model], protocol=protocol,
            manifest=self.manifest, metadata=dict(info, seed=42, device=self.device),
        )
        return self._result_table(result, condition)

    @staticmethod
    def _result_table(result, condition):
        keys = ["auroc", "average_precision", "f1", "recall", "false_positive_rate"]
        return pd.DataFrame([{k: result[k] for k in keys}], index=[condition]).round(4)
