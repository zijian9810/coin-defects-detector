"""Extract pooled DINOv1 ViT-B/16 block outputs from full coin photographs."""
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor


DINO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = DINO_DIR / "pretrained" / "dino_vitbase16_pretrain.pth"

# Meta's DINO modules import each other from the source directory.
upstream = DINO_DIR / "vendor" / "dino"
sys.path.insert(0, str(upstream))
from vision_transformer import vit_base


def _resolve_device(device):
    
    if device != "auto":
        selected = torch.device(device)

        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{selected}', but CUDA is unavailable.")

        if selected.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(f"Requested device '{selected}', but MPS is unavailable.")

        return selected

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_encoder(checkpoint_path):
    """Load Meta's pretrained DINOv1 ViT-B/16 backbone weights."""
    model = vit_base(patch_size=16)
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.eval()
    model.requires_grad_(False)
    return model


def _pool_last_four(model, images):
    """Average the 196 patch tokens in each of blocks 9 through 12."""
    tokens = model.prepare_tokens(images)
    pooled = []
    for layer_number, block in enumerate(model.blocks, start=1):
        tokens = block(tokens)
        if layer_number == 12:
            tokens = model.norm(tokens)  
        if layer_number >= 9:
            patches = tokens[:, 1:]  # Token 0 is the whole-image CLS token.
            pooled.append(patches.mean(dim=1, dtype=torch.float32))
    return torch.stack(pooled, dim=1)


@torch.no_grad()
def extract_features(image_paths, checkpoint_path=DEFAULT_CHECKPOINT, *, batch_size=4, device="auto"):
    """Return CPU float32 features [N, 4, 768] in input order and block order 9–12."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    image_paths = list(image_paths)
    if not image_paths:
        return torch.empty((0, 4, 768), dtype=torch.float32, device="cpu")

    device = _resolve_device(device)
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    preprocess = Compose([
        Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        ToTensor(),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    model = _load_encoder(checkpoint_path).to(device=device, dtype=dtype)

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
