"""Frozen DINOv1 ViT-B/16 features for linear probes and patch retrieval."""
import sys
from pathlib import Path

import torch
from torch import nn

DINO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = DINO_DIR / "pretrained" / "dino_vitbase16_pretrain.pth"
UPSTREAM = DINO_DIR / "vendor" / "dino"
PATCH_SIZE = 16
GRID_SIZE = 224 // PATCH_SIZE
EMBED_DIM = 768


def load_encoder(checkpoint, device):
    """Load the published ViT-B/16 weights without a classification head."""
    # Meta's vision_transformer imports utils from the same source directory.
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from DINO.vendor.dino.vision_transformer import vit_base

    model = vit_base(patch_size=PATCH_SIZE)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


@torch.no_grad()
def pool_last_four(model, images):
    """Return [B, 4, 768] by averaging the 196 patches of each block separately."""
    tokens = model.prepare_tokens(images)
    pooled = []
    for layer, block in enumerate(model.blocks, start=1):
        tokens = block(tokens)
        if layer == 12:
            # As in the original DINO probe, only the final block uses LayerNorm.
            tokens = model.norm(tokens)
        if layer >= 9:
            pooled.append(tokens[:, 1:].mean(dim=1, dtype=torch.float32))  # Skip CLS.
    return torch.stack(pooled, dim=1)


class PatchEncoder(nn.Module):
    """Keep all final-block patches in raster order for same-position kNN."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    @torch.no_grad()
    def forward(self, images):
        # The regular DINO forward returns only CLS. This API includes final LayerNorm.
        tokens = self.encoder.get_intermediate_layers(images, n=1)[0]
        return tokens[:, 1:, :]  # [B, 196, 768]. encoding.encode applies L2 normalization.


def load_patch_encoder(checkpoint, device):
    return PatchEncoder(load_encoder(checkpoint, device)).eval()
