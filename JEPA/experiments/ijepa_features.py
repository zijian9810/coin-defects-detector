"""Extract pooled I-JEPA ViT-H/14 block outputs from full coin photographs."""
import sys
from pathlib import Path
from time import monotonic

import torch
from PIL import Image, ImageOps
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

# Meta's repository imports its own modules from the top-level "src" directory.
upstream = Path(__file__).resolve().parents[1] / "vendor" / "ijepa"
if not (upstream / "src/models/vision_transformer.py").is_file():
    raise ImportError("Fetch Meta's I-JEPA code with: git submodule update --init JEPA/vendor/ijepa")
sys.path.insert(0, str(upstream))
from src.models.vision_transformer import vit_huge


def _resolve_device(device):
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_target(checkpoint):
    """Load the original ViT-H/14 target encoder from Meta's training checkpoint."""
    payload = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    model = vit_huge(img_size=[224], patch_size=14)
    weights = {k.removeprefix("module."): v for k, v in payload["target_encoder"].items()}
    model.load_state_dict(weights, assign=True)
    return model


@torch.inference_mode()
def extract_features(image_paths, checkpoint_path, *, batch_size=4, device="auto"):
    """Return CPU float32 features of shape [images, 4, 1280], in block order 29–32."""
    image_paths = list(image_paths)
    if batch_size < 1 or not image_paths:
        raise ValueError("Feature extraction requires images and a positive batch size")
    checkpoint = Path(checkpoint_path)
    device = _resolve_device(device)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    preprocess = Compose([
        Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    model = _load_target(checkpoint).eval().requires_grad_(False).to(device=device, dtype=dtype)
    # Blocks 29–31 expose their residual outputs. The public encoder applies
    # its pretrained output layer norm to block 32 before returning the tokens.
    pooled = []

    def pool_intermediate(_module, _inputs, tokens):
        pooled.append(tokens.mean(dim=1, dtype=torch.float32))

    hooks = [block.register_forward_hook(pool_intermediate) for block in model.blocks[-4:-1]]
    features = []
    started = last_report = monotonic()
    print(f"Encoding {len(image_paths)} images on {device} ({dtype}, batch size {batch_size})", flush=True)
    try:
        for start in range(0, len(image_paths), batch_size):
            images = []
            for path in image_paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(preprocess(ImageOps.exif_transpose(image).convert("RGB")))
            pixels = torch.stack(images).to(device, dtype=dtype)
            pooled.clear()
            final = model(pixels)
            pooled.append(final.mean(dim=1, dtype=torch.float32))
            batch = torch.stack(pooled, dim=1).cpu()
            if batch.shape[1:] != (4, 1280) or not torch.isfinite(batch).all():
                raise ValueError(f"Invalid features in image batch starting at row {start}")
            features.append(batch)
            stop = start + len(images)
            now = monotonic()
            if start == 0 or now - last_report >= 30 or stop == len(image_paths):
                print(f"Encoded {stop}/{len(image_paths)} images in {now - started:.1f}s", flush=True)
                last_report = now
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat(features)
