"""Extract pooled I-JEPA ViT-H/14 block outputs from full coin photographs."""
from pathlib import Path
from time import monotonic

import torch
from PIL import Image, ImageOps
from transformers import IJepaConfig, IJepaModel, ViTImageProcessor


def _resolve_device(device):
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_target(checkpoint):
    """Load Meta's target encoder directly; ignore optimizer, online encoder, and predictor."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected Meta's original I-JEPA training checkpoint: {checkpoint}")
    payload = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    if "target_encoder" not in payload:
        raise ValueError("The checkpoint must contain an explicit target_encoder state dict")
    target = {key.removeprefix("module."): tensor for key, tensor in payload["target_encoder"].items()}
    state = {"embeddings.position_embeddings": target.pop("pos_embed")}
    projection_names = {
        "patch_embed.proj": "embeddings.patch_embeddings.projection",
        "norm": "layernorm",
    }
    block_names = {
        "norm1": "layernorm_before",
        "norm2": "layernorm_after",
        "attn.proj": "attention.output.dense",
        "mlp.fc1": "intermediate.dense",
        "mlp.fc2": "output.dense",
    }
    for index in range(32):
        original = f"blocks.{index}."
        converted = f"encoder.layer.{index}."
        for old, new in block_names.items():
            projection_names[original + old] = converted + new
        for param in ("weight", "bias"):
            qkv = target.pop(original + "attn.qkv." + param)
            for name, part in zip(("query", "key", "value"), qkv.chunk(3, dim=0), strict=True):
                state[converted + "attention.attention." + name + "." + param] = part
    for old, new in projection_names.items():
        for param in ("weight", "bias"):
            state[f"{new}.{param}"] = target.pop(f"{old}.{param}")
    if target:
        raise ValueError(f"Unexpected target encoder parameters: {sorted(target)}")
    config = IJepaConfig(
        hidden_size=1280, intermediate_size=5120, num_hidden_layers=32, num_attention_heads=16,
        image_size=224, patch_size=14, layer_norm_eps=1e-6, attn_implementation="sdpa",
    )
    with torch.device("meta"):
        model = IJepaModel(config, add_pooling_layer=False)
    model.load_state_dict(state, strict=True, assign=True)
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
    # Match the 224px ViT-H/14 image processor published as facebook/ijepa_vith14_1k.
    processor = ViTImageProcessor(
        size={"height": 224, "width": 224}, image_mean=[0.5] * 3, image_std=[0.5] * 3,
        resample=Image.Resampling.BILINEAR,
    )
    model = _load_target(checkpoint).eval().requires_grad_(False).to(device=device, dtype=dtype)
    # Blocks 29–31 expose their residual outputs. The public encoder applies
    # its pretrained output layer norm to block 32 before returning the tokens.
    pooled = []

    def pool_intermediate(_module, _inputs, tokens):
        pooled.append(tokens.mean(dim=1, dtype=torch.float32))

    hooks = [block.register_forward_hook(pool_intermediate) for block in model.encoder.layer[28:31]]
    features = []
    started = last_report = monotonic()
    print(f"Encoding {len(image_paths)} images on {device} ({dtype}, batch size {batch_size})", flush=True)
    try:
        for start in range(0, len(image_paths), batch_size):
            images = []
            for path in image_paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(ImageOps.exif_transpose(image).convert("RGB"))
            pixels = processor(images=images, return_tensors="pt").pixel_values
            pooled.clear()
            final = model(pixel_values=pixels.to(device, dtype=dtype)).last_hidden_state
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
