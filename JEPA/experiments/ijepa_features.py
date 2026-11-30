"""Extract pooled I-JEPA ViT-H/14 block outputs from full coin photographs."""
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

# Meta's repository imports its own modules from the top-level "src" directory.
upstream = Path(__file__).resolve().parents[1] / "vendor" / "ijepa"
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
    weights = {name.removeprefix("module."): value for name, value in payload["target_encoder"].items()}
    model.load_state_dict(weights, assign=True)
    return model


def _pool_last_four(model, images):
    """Return one vector per coin per layer, in order from layer 29 to layer 32."""
    # Every image is 224 × 224, so each patch has a matching position in pos_embed.
    tokens = model.patch_embed(images) + model.pos_embed
    pooled = []
    for layer_number, block in enumerate(model.blocks, start=1):
        tokens = block(tokens)
        if layer_number == 32:
            tokens = model.norm(tokens)  # Meta normalizes the final layer's output.
        if layer_number >= 29:
            pooled.append(tokens.mean(dim=1, dtype=torch.float32))  # Average over patches.
    return torch.stack(pooled, dim=1)


def extract_features(image_paths, checkpoint_path, *, batch_size=4, device="auto"):
    """Return CPU float32 features of shape [images, 4, 1280], in block order 29–32."""
    image_paths = list(image_paths)
    device = _resolve_device(device)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    preprocess = Compose([
        Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize(mean=[0.5] * 3, std=[0.5] * 3),
    ])
    model = _load_target(checkpoint_path)
    model.eval()
    model.requires_grad_(False)  # Freeze the encoder.
    model.to(device=device, dtype=dtype)
    features = []
    for start in range(0, len(image_paths), batch_size):
        images = []
        for path in image_paths[start:start + batch_size]:
            with Image.open(path) as image:
                rgb_image = ImageOps.exif_transpose(image).convert("RGB")
                images.append(preprocess(rgb_image))
        pixels = torch.stack(images).to(device=device, dtype=dtype)
        features.append(_pool_last_four(model, pixels).cpu())
    return torch.cat(features)
