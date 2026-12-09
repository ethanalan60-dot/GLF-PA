"""Pinned frozen DINOv3 image-only features, compatible tensor shape with old heads.

The cache schema identifies DINOv3, its 592-pixel input and timm implementation.
No mask, annotation, validity-mask, support label, or development label is read.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights/dinov3_vitl16_lvd1689m/model.safetensors"
CONFIG = WEIGHTS.with_name("config.json")
MANIFEST = ROOT / "dinov3_weights_manifest.json"
MODEL_ID = "timm/vit_large_patch16_dinov3.lvd1689m"
REVISION = "30c1109559f65dea34316b0d4842d35c5771fe11"
SCHEMA = "reviewed_dinov3_timm_pure_image_v1"
INPUT_SIZE = 592
GRID_SIZE = 37
CHANNELS = 1024
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
PREPROCESS = {
    "input_size": [INPUT_SIZE, INPUT_SIZE], "patch_size": 16,
    "grid_size": [GRID_SIZE, GRID_SIZE], "color": "RGB uint8 / 255",
    "resize": "torch bicubic align_corners=False antialias=True",
    "mean": MEAN, "std": STD,
    "crop": "No central crop; caller window resized in full",
    "rope": "timm native float32 periods; no extra bf16 truncation",
    "encoder_precision": "CUDA autocast bfloat16; CPU float32",
    "cache_precision": "float16",
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metadata(weights=WEIGHTS):
    import timm
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    pcfg = cfg["pretrained_cfg"]
    if pcfg["mean"] != MEAN or pcfg["std"] != STD or pcfg["interpolation"] != "bicubic":
        raise ValueError("Pinned model preprocessing changed")
    digest = sha256(weights)
    if weights.resolve() == WEIGHTS.resolve() and MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        entry = next(x for x in manifest["artifacts"] if x["file"] == "model.safetensors")
        if digest != entry["sha256"]:
            raise ValueError("DINOv3 checkpoint hash changed")
    return {
        "id": MODEL_ID, "model_id": MODEL_ID,
        "encoder_id": "dinov3_timm_vitl16_lvd1689m",
        "architecture": "vit_large_patch16_dinov3",
        "weights_path": weights.name, "weights_sha256": digest,
        "reference_commit": REVISION, "revision": REVISION,
        "input_size": INPUT_SIZE, "patch_size": 16, "grid_size": GRID_SIZE,
        "normalization": {"mean": MEAN, "std": STD},
        "resize": PREPROCESS["resize"], "feature_dtype": "float16",
        "timm_version": timm.__version__,
        "preprocess": PREPROCESS, "config_sha256": sha256(CONFIG),
        "encoder_code_sha256": sha256(__file__), "labels_read": False,
    }


def encoder(device="cuda", weights=WEIGHTS):
    """Load frozen timm model strictly; works on CPU for interface verification."""
    import timm
    from safetensors.torch import load_file
    info = metadata(weights)
    model = timm.create_model(
        "vit_large_patch16_dinov3.lvd1689m", pretrained=False,
        img_size=INPUT_SIZE, dynamic_img_size=True, num_classes=0,
    )
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    model.eval().requires_grad_(False)
    model = model.to(device)
    model._iaps_encoder_metadata = info
    if model.num_features != CHANNELS or model.num_prefix_tokens != 5:
        raise ValueError("Unexpected DINOv3-L token layout")
    return model


def preprocess(rgb, device):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB uint8 image [H,W,3]")
    x = torch.from_numpy(np.ascontiguousarray(rgb.copy())).permute(2, 0, 1)[None].to(device=device, dtype=torch.float32) / 255
    x = F.interpolate(x, size=(INPUT_SIZE, INPUT_SIZE), mode="bicubic", align_corners=False, antialias=True)
    return (x - x.new_tensor(MEAN)[None, :, None, None]) / x.new_tensor(STD)[None, :, None, None]


@torch.inference_mode()
def features(model, rgb):
    device = next(model.parameters()).device
    x = preprocess(rgb, device)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with ctx:
        encoded = model.forward_features(x)
    z = encoded[:, model.num_prefix_tokens:, :]
    if z.shape != (1, GRID_SIZE * GRID_SIZE, CHANNELS):
        raise ValueError(f"Unexpected feature shape {tuple(z.shape)}")
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite DINOv3 features")
    return z[0].float()


def windows_for_size(height, width):
    def offsets(n):
        if n <= 640:
            return [0]
        return sorted(set(list(range(0, n - 640 + 1, 480)) + [n - 640]))
    windows = [(0, height, 0, width)]
    if max(height, width) > 640:
        windows += [(y, min(y + 640, height), x, min(x + 640, width)) for y in offsets(height) for x in offsets(width)]
    return windows


def build_or_read_cache(image_record, model, directory, encoder_info=None):
    """Read only id/image/image_sha256; other record keys are not interpreted."""
    rid = str(image_record["id"])
    path = Path(image_record["image"])
    image_hash = str(image_record["image_sha256"])
    info = encoder_info if encoder_info is not None else model._iaps_encoder_metadata
    descriptor = {"schema": SCHEMA, "source_id": rid, "image_sha256": image_hash, "encoder": info}
    key = hashlib.sha256(json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / (rid + ".pt")
    if destination.exists():
        bundle = torch.load(destination, map_location="cpu", weights_only=True)
        if bundle.get("schema") != SCHEMA or bundle.get("cache_key") != key:
            raise ValueError(f"Cache provenance mismatch: {rid}")
        if bundle["features"].shape != (len(bundle["windows"]), GRID_SIZE**2, CHANNELS):
            raise ValueError(f"Cache feature shape mismatch: {rid}")
        return bundle, destination, False
    if sha256(path) != image_hash:
        raise ValueError(f"Image checksum mismatch: {rid}")
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    windows = windows_for_size(*rgb.shape[:2])
    zs = [features(model, rgb[y0:y1, x0:x1]).cpu().half() for y0, y1, x0, x1 in windows]
    bundle = dict(
        schema=SCHEMA, cache_key=key, source_id=rid,
        encoder_id="dinov3_timm_vitl16_lvd1689m",
        image_sha256=image_hash, weights_sha256=info["weights_sha256"],
        helper_sha256=info["encoder_code_sha256"], encoder=info,
        windows=windows, size=list(rgb.shape[:2]), features=torch.stack(zs),
        precision="bfloat16 encoder -> float16 cache (CUDA)", image_view_size=INPUT_SIZE,
        labels_read=False,
    )
    temp = destination.with_suffix(".pt.partial")
    torch.save(bundle, temp)
    temp.replace(destination)
    return bundle, destination, True
