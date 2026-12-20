"""Batch and normalize RGB coins for frozen inference, and cache the features."""
import json

import numpy as np
import torch
import torchvision
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import Normalize

from coin_data.cache import Prepared, cached_folder, file_info

RGB_NORMALIZATION = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
IMAGENET_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_batches(inputs, forward, *, device, batch_size,
                   normalization=RGB_NORMALIZATION, memory_format=torch.contiguous_format):
    """Yield CPU outputs and the number of prepared images in each batch."""
    loader = DataLoader(inputs, batch_size=batch_size, shuffle=False, collate_fn=list)
    normalize = Normalize(*normalization, inplace=True)
    for number, batch in enumerate(loader, start=1):
        # Convert RGB pixels from (batch, height, width, channels) to PyTorch order.
        images = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
        images = images.contiguous(memory_format=memory_format).float() / 255
        with torch.no_grad():
            features = forward(normalize(images).to(device)).cpu()
        if number % 20 == 0 or number == len(loader):
            print(f"Encoded batch {number}/{len(loader)} on {device}", flush=True)
        yield features, len(batch)


@torch.inference_mode()
def encode(images, model, path, shape, device, batch_size):
    """Write kNN features one batch at a time. The patch bank is several GB."""
    features = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=shape)
    batches = encode_batches(images, model, device=device, batch_size=batch_size,
                             memory_format=torch.channels_last)
    start = 0
    for vectors, _ in batches:
        end = start + len(vectors)
        features[start:end] = F.normalize(vectors, dim=-1).numpy()
        start = end
    features.flush()


def extract(prepared: Prepared, checkpoint, cache_dir, device, batch_size, *,
            method, shape, load, cache_version=2):
    """Load the frozen model only when its features are missing from the cache."""
    device = resolve_device(device)
    torch.set_num_threads(4)
    print(f"{method} on {device} · {len(prepared.images)} coins", flush=True)
    settings = dict(
        method=method, version=cache_version, checkpoint=file_info(checkpoint),
        input_cache=prepared.directory.name, shape=(len(prepared.images), *shape),
        mean=0.5, std=0.5, dtype="float32", batch_size=batch_size, device=str(device),
        torch=str(torch.__version__), torchvision=str(torchvision.__version__),
    )

    def build(folder):
        model = load(checkpoint, device)
        encode(prepared.images, model, folder / "features.npy", settings["shape"], device, batch_size)

    folder = cached_folder(cache_dir / "features", settings, build)
    return np.load(folder / "features.npy", mmap_mode="r"), {"settings": settings}


def score_rows(development, index, scores):
    """Attach labels only after the detectors have produced all scores."""
    rows = []
    for row, metadata, score in zip(development, index, scores, strict=True):
        if metadata["image_id"] != row["image_id"]:
            raise ValueError("Development IDs differ from the feature order")
        rows.append(dict(row, anomaly_score=float(score), face=metadata["face"],
                         rotation_ccw_degrees=metadata["rotation_ccw_degrees"]))
    return rows


def cached_npz(path, metadata, compute):
    """Reuse pooled features only for the same images, splits and preprocessing."""
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if json.loads(str(saved["metadata"])) != metadata:
                raise ValueError("Feature cache does not match image order, split, or preprocessing")
            return saved["features"]
    features = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=features, metadata=json.dumps(metadata))
    return features
