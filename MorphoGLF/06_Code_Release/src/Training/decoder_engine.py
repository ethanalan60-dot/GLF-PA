"""Frozen DINOv2 feature decoders for the reviewed development experiment.

Public API
----------
``fit(bundles, records, seed, config, output_dir)`` accepts matching ordered
lists, or dictionaries keyed by source ID; records must all have split=train.
It returns (head, mean, std, training_info). Only the supplied TRAIN records
are used for normalization, targets, loss weighting, and fitting.

``predict(bundle, head, mean, std, config)`` reads an image-only feature bundle
and returns float32 native-resolution ``whole`` and Hann-weighted ``crops``
probability arrays. The caller chooses a fixed/tuned blend and threshold.
It does not access any label, record, or filesystem target.

This is a new exploratory engine, not a change to the frozen legacy baseline.
Grid D4 augmentation rotates cached feature maps; it is not re-encoding a
rotated image and must not be described as encoder-level image augmentation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


DEFAULTS = {
    "architecture": "linear", "hidden": 128, "dropout": 0.1,
    "steps": 600, "lr": 0.001, "weight_decay": 0.01,
    "batch_size": 16, "target_size": 148, "target_mode": "soft",
    "dice_weight": 0.0, "pos_weight": 1.0, "max_pos_weight": 4.0,
    "augment": True, "amp": True, "device": "cuda",
    "min_lr_ratio": 0.1, "warmup_steps": 20, "gradient_clip": 5.0,
    "interpolation": "probability", "log_every": 100,
    "threads": 4,
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf8")
    os.replace(temporary, path)


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


class SpatialHead(nn.Module):
    """A linear prediction plus a small nonlinear spatial residual."""
    def __init__(self, width, dropout):
        super().__init__()
        groups = math.gcd(width, 8)
        self.skip = nn.Conv2d(1024, 1, 1)
        self.project = nn.Sequential(nn.Conv2d(1024, width, 1),
                                     nn.GroupNorm(groups, width), nn.GELU())
        self.spatial = nn.Sequential(nn.Conv2d(width, width, 3, padding=1),
                                     nn.GroupNorm(groups, width), nn.GELU(),
                                     nn.Dropout2d(dropout), nn.Conv2d(width, 1, 1))

    def forward(self, x):
        return self.skip(x) + self.spatial(self.project(x))


def resolve_config(config):
    c = dict(DEFAULTS)
    c.update(config)
    if c["architecture"] not in {"linear", "mlp", "spatial"}:
        raise ValueError("architecture must be linear, mlp, or spatial")
    if c["target_mode"] not in {"soft", "hard"}:
        raise ValueError("target_mode must be soft or hard")
    if c["interpolation"] not in {"probability", "logits"}:
        raise ValueError("interpolation must be probability or logits")
    for key in ("steps", "batch_size", "hidden", "target_size", "log_every", "threads"):
        if int(c[key]) < 1:
            raise ValueError(f"{key} must be positive")
        c[key] = int(c[key])
    for key in ("lr", "weight_decay", "dice_weight", "gradient_clip"):
        if not np.isfinite(float(c[key])) or float(c[key]) < 0:
            raise ValueError(f"Invalid {key}")
    if float(c["lr"]) == 0 or not 0 <= float(c["dropout"]) < 1:
        raise ValueError("Positive lr and dropout in [0, 1) required")
    if not 0 <= float(c["min_lr_ratio"]) <= 1:
        raise ValueError("min_lr_ratio must be in [0,1]")
    return c


def build_head(config):
    c = resolve_config(config)
    if c["architecture"] == "linear":
        return nn.Conv2d(1024, 1, 1)
    if c["architecture"] == "mlp":
        return nn.Sequential(nn.Conv2d(1024, c["hidden"], 1), nn.GELU(),
                             nn.Dropout2d(c["dropout"]),
                             nn.Conv2d(c["hidden"], 1, 1))
    return SpatialHead(c["hidden"], c["dropout"])


def _ordered_inputs(bundles, records):
    if isinstance(records, dict):
        records = list(records.values())
    records = list(records)
    if isinstance(bundles, dict):
        bundles = [bundles[r["id"]] for r in records]
    bundles = list(bundles)
    if not records or len(records) != len(bundles):
        raise ValueError("Expected nonempty matching training records and bundles")
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate training IDs")
    if any(r.get("split") != "train" for r in records):
        raise ValueError("Fitting accepts only records explicitly assigned split=train")
    for bundle, record in zip(bundles, records):
        if bundle.get("source_id") != record["id"]:
            raise ValueError("Record and bundle source ID mismatch")
        if bundle.get("image_sha256") != record.get("image_sha256"):
            raise ValueError("Record and bundle image hash mismatch")
        _check_bundle(bundle)
    return bundles, records


def _check_bundle(bundle):
    if set(bundle) & {"labels", "mask", "targets"}:
        raise ValueError("Feature bundle must contain image features only")
    if bundle["features"].shape != (len(bundle["windows"]), 1369, 1024):
        raise ValueError("Expected [views,37*37,1024] frozen features")
    height, width = map(int, bundle["size"])
    if list(bundle["windows"][0]) != [0, height, 0, width]:
        raise ValueError("The first cached view must be the whole image")
    for y0, y1, x0, x1 in bundle["windows"]:
        if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
            raise ValueError("Invalid view window")


def targets_for_windows(mask, valid, windows, size=148, mode="soft"):
    """Area foreground occupancy; cells touching any void are ignored.

    Mask convention is 0=background, 1=foreground, 255=ignore. A 255-valued
    foreground mask is deliberately not accepted as a positive target.
    """
    mask, valid = np.asarray(mask), np.asarray(valid, dtype=bool)
    if mask.shape != valid.shape or mask.ndim != 2:
        raise ValueError("Mask and valid footprint must be aligned 2-D arrays")
    if not set(np.unique(mask)).issubset({0, 1, 255}):
        raise ValueError("Expected mask values 0,1,255")
    valid = valid & (mask != 255)
    targets, weights, grid_valid = [], [], []
    for y0, y1, x0, x1 in windows:
        positive = torch.from_numpy((mask[y0:y1, x0:x1] == 1).astype(np.float32))[None, None]
        footprint = torch.from_numpy(valid[y0:y1, x0:x1].astype(np.float32))[None, None]
        if mode == "hard":
            target = F.interpolate(positive, (size, size), mode="nearest")
        elif mode == "soft":
            target = F.interpolate(positive, (size, size), mode="area")
        else:
            raise ValueError("Unknown target mode")
        keep = F.adaptive_max_pool2d(1 - footprint, (size, size)) == 0
        grid_keep = F.adaptive_max_pool2d(1 - footprint, (37, 37)) == 0
        targets.append(target[0])
        weights.append(keep[0])
        grid_valid.append(grid_keep[0])
    return torch.stack(targets), torch.stack(weights), torch.stack(grid_valid)


def _load_training_targets(record, bundle, config):
    for key, hash_key in (("image", "image_sha256"), ("mask", "mask_sha256"),
                          ("valid_mask", "valid_sha256")):
        expected = record.get(hash_key)
        if key == "valid_mask":
            expected = expected or record.get("valid_mask_sha256")
        if not expected or sha(record[key]) != expected:
            raise ValueError(f"Changed or unhashed training {key}: {record['id']}")
    with Image.open(record["mask"]) as im:
        mask = np.asarray(im.convert("L"))
    with Image.open(record["valid_mask"]) as im:
        valid = np.asarray(im.convert("L")) > 0
    with Image.open(record["image"]) as im:
        rgba = np.asarray(im.convert("RGBA"))
    if list(mask.shape) != list(bundle["size"]) or rgba.shape[:2] != mask.shape:
        raise ValueError("Cached features and source targets have different geometry")
    valid = valid & (rgba[:, :, 3] > 0)
    return targets_for_windows(mask, valid, bundle["windows"],
                               config["target_size"], config["target_mode"])


def _transform(x, k, flip):
    x = torch.rot90(x, k, (-2, -1))
    return x.flip(-1) if flip else x


def fit(bundles, records, seed, config, output_dir):
    """Fit only supplied training data, save fixed-final-step checkpoint."""
    c = resolve_config(config)
    bundles, records = _ordered_inputs(bundles, records)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "head.pt").exists():
        raise FileExistsError("Refusing to overwrite a completed decoder checkpoint")
    torch.set_num_threads(c["threads"])
    seed_everything(seed)
    device = torch.device(c["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback")
    use_amp = bool(c["amp"] and device.type == "cuda")
    if use_amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requested bfloat16 autocast unsupported on this GPU")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    started = time.perf_counter()
    target_tensors, valid_tensors, grid_tensors = [], [], []
    for bundle, record in zip(bundles, records):
        target, valid, grid = _load_training_targets(record, bundle, c)
        target_tensors.append(target)
        valid_tensors.append(valid)
        grid_tensors.append(grid)
    target = torch.cat(target_tensors).to(device)
    valid = torch.cat(valid_tensors).to(device)
    grid_valid = torch.cat(grid_tensors).to(device)
    if not bool(valid.any()) or not bool(((target > 0) & valid).any()):
        raise ValueError("No valid foreground supervision; do not redraw training subset")
    raw = torch.cat([b["features"] for b in bundles]).to(device=device, dtype=torch.float32)
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("Nonfinite frozen features")
    admitted = raw.reshape(-1, 1024)[grid_valid.reshape(-1)]
    if admitted.shape[0] < 2:
        raise ValueError("Insufficient valid feature cells for normalization")
    # Both moments are calculated on training-only valid feature cells.
    variance, mean = torch.var_mean(admitted, dim=0, unbiased=True)
    std = variance.sqrt().clamp_min(0.05)
    del admitted
    normalized = ((raw - mean) / std).clamp(-10, 10)
    x = normalized.transpose(1, 2).reshape(-1, 1024, 37, 37)
    x = x.to(dtype=torch.bfloat16 if use_amp else torch.float32,
             memory_format=torch.channels_last)
    del raw, normalized, grid_valid
    head = build_head(c).to(device=device, memory_format=torch.channels_last)
    initial_hash = hashlib.sha256(b"".join(
        v.detach().cpu().contiguous().numpy().tobytes() for v in head.state_dict().values())).hexdigest()
    positive_mass = float((target * valid).sum().item())
    negative_mass = float(((1 - target) * valid).sum().item())
    if c["pos_weight"] == "balanced":
        positive_weight = min(float(c["max_pos_weight"]), max(0.25, negative_mass / positive_mass))
    else:
        positive_weight = float(c["pos_weight"])
    if not math.isfinite(positive_weight) or positive_weight <= 0:
        raise ValueError("pos_weight must be finite and positive")
    pos_weight = torch.tensor(positive_weight, device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    batch_size = min(c["batch_size"], len(x))
    losses = []
    warmup = min(int(c["warmup_steps"]), c["steps"] // 10)
    training_started = time.perf_counter()
    head.train()
    for step in range(1, c["steps"] + 1):
        if warmup and step <= warmup:
            factor = step / warmup
        else:
            phase = (step - warmup - 1) / max(c["steps"] - warmup - 1, 1)
            factor = c["min_lr_ratio"] + (1 - c["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * phase))
        for group in optimizer.param_groups:
            group["lr"] = c["lr"] * factor
        indices = torch.randint(len(x), (batch_size,), device=device)
        xb, yb, vb = x[indices], target[indices], valid[indices]
        if c["augment"]:
            k, flip = random.randrange(4), bool(random.randrange(2))
            xb, yb, vb = [_transform(v, k, flip) for v in (xb, yb, vb)]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = head(xb)
        logits = F.interpolate(logits.float(), (c["target_size"], c["target_size"]),
                               mode="bilinear", align_corners=False)
        weights = vb.float()
        bce_map = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight, reduction="none")
        bce = (bce_map * weights).sum() / weights.sum().clamp_min(1)
        probability = logits.sigmoid()
        dice = 1 - (2 * (probability * yb * weights).sum() + 1) / (
            ((probability + yb) * weights).sum() + 1)
        loss = bce + c["dice_weight"] * dice
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        if c["gradient_clip"]:
            torch.nn.utils.clip_grad_norm_(head.parameters(), c["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % c["log_every"] == 0 or step == c["steps"]:
            entry = dict(step=step, loss=float(loss.detach()), bce=float(bce.detach()),
                         dice_loss=float(dice.detach()), lr=optimizer.param_groups[0]["lr"],
                         elapsed_seconds=time.perf_counter() - started)
            losses.append(entry)
            atomic_json(output_dir / "training_progress.json", dict(status="running", **entry))
            print(json.dumps(dict(event="decoder_step", **entry)), flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - training_started
    for value in head.state_dict().values():
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite final head parameter")
    head.eval()
    info = dict(status="completed", seed=int(seed), config=c,
                training_ids=[r["id"] for r in records], training_images=len(records),
                training_views=len(x), training_valid_dense_cells=int(valid.sum().item()),
                positive_mass=positive_mass, negative_mass=negative_mass,
                effective_pos_weight=positive_weight, batch_size=batch_size,
                steps=c["steps"], initial_head_sha256=initial_hash,
                parameter_count=sum(v.numel() for v in head.parameters()),
                losses=losses, training_seconds=training_seconds,
                total_seconds=time.perf_counter() - started,
                evaluation_labels_read=False, normalization="training-only valid feature cells",
                selection="fixed final optimizer step; no checkpoint selection",
                augmentation="D4 on cached feature and target grids" if c["augment"] else "none",
                precision="bfloat16 convolution with float32 loss" if use_amp else "float32",
                torch_version=str(torch.__version__), engine_sha256=sha(__file__),
                device=str(device), gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                bitwise_reproducibility_guaranteed=False)
    checkpoint = dict(schema="reviewed_decoder_v1", config=c, seed=int(seed),
                      state_dict={k: v.detach().cpu() for k, v in head.state_dict().items()},
                      mean=mean.detach().cpu(), std=std.detach().cpu(), training_info=info,
                      optimizer=optimizer.state_dict(), torch_rng_state=torch.get_rng_state(),
                      cuda_rng_state=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                      numpy_rng_state=np.random.get_state(), python_rng_state=random.getstate())
    temporary = output_dir / f"head.pt.{os.getpid()}.tmp"
    torch.save(checkpoint, temporary)
    os.replace(temporary, output_dir / "head.pt")
    atomic_json(output_dir / "training_info.json", info)
    atomic_json(output_dir / "training_progress.json", dict(status="completed", step=c["steps"],
                                                            total_seconds=info["total_seconds"]))
    return head, mean.detach(), std.detach(), info


def predict(bundle, head, mean, std, config):
    """Predict all cached views without reading labels or choosing a threshold."""
    c = resolve_config(config)
    _check_bundle(bundle)
    device = next(head.parameters()).device
    mean, std = mean.to(device), std.to(device)
    h, w = map(int, bundle["size"])
    use_amp = bool(c["amp"] and device.type == "cuda")
    acc, weights = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    head.eval()
    with torch.inference_mode():
        feature = bundle["features"].to(device=device, dtype=torch.float32)
        feature = ((feature - mean) / std).clamp(-10, 10)
        feature = feature.transpose(1, 2).reshape(-1, 1024, 37, 37)
        feature = feature.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = head(feature)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite prediction logits")
        for i, (y0, y1, x0, x1) in enumerate(bundle["windows"]):
            grid = logits[i:i+1].float()
            if c["interpolation"] == "probability":
                p = F.interpolate(grid.sigmoid(), (y1-y0, x1-x0), mode="bilinear", align_corners=False)
            else:
                p = F.interpolate(grid, (y1-y0, x1-x0), mode="bilinear", align_corners=False).sigmoid()
            p = p[0, 0].cpu().numpy()
            if i == 0:
                whole = p
            else:
                wy = np.maximum(np.hanning(y1-y0), 0.05)
                wx = np.maximum(np.hanning(x1-x0), 0.05)
                weight = (wy[:, None] * wx[None, :]).astype(np.float32)
                acc[y0:y1, x0:x1] += p * weight
                weights[y0:y1, x0:x1] += weight
    crops = np.divide(acc, weights, out=whole.copy(), where=weights > 0) if len(bundle["windows"]) > 1 else whole.copy()
    return dict(whole=whole.astype(np.float32), crops=crops.astype(np.float32))


def load_checkpoint(path, device="cuda"):
    # Historical heads also carry the NumPy MT19937 uint32 state.
    numeric_types = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    with torch.serialization.safe_globals(numeric_types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != "reviewed_decoder_v1":
        raise ValueError("Unexpected decoder checkpoint schema")
    head = build_head(checkpoint["config"]).to(device=device, memory_format=torch.channels_last)
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    head.eval()
    return (head, checkpoint["mean"].to(device), checkpoint["std"].to(device),
            checkpoint["config"], checkpoint["training_info"])


def self_test():
    """Synthetic CPU contracts for masks, alignment, leakage and serialization."""
    import tempfile
    torch.set_num_threads(2)
    target = np.zeros((74, 74), np.uint8)
    target[0:2, 0:2] = 1
    target[8, 8] = 255
    valid = np.ones_like(target, dtype=bool)
    valid[4, 4] = False
    y, v, g = targets_for_windows(target, valid, [(0, 74, 0, 74)], 37)
    assert y[0, 0, 0, 0] == 1 and not v[0, 0, 2, 2] and not v[0, 0, 4, 4]
    partial = np.zeros((74, 74), np.uint8)
    partial[0, 0] = 1
    y, _, _ = targets_for_windows(partial, np.ones_like(partial), [(0, 74, 0, 74)], 37)
    assert y[0, 0, 0, 0] == 0.25
    with tempfile.TemporaryDirectory(prefix="decoder_contract_") as directory:
        d = Path(directory)
        Image.fromarray(np.full((74, 74, 4), 255, np.uint8)).save(d / "image.png")
        Image.fromarray(target).save(d / "mask.png")
        Image.fromarray(valid.astype(np.uint8)*255).save(d / "valid.png")
        record = dict(id="synthetic", split="train", image=str(d/"image.png"),
                      mask=str(d/"mask.png"), valid_mask=str(d/"valid.png"))
        for key, hash_key in (("image", "image_sha256"), ("mask", "mask_sha256"), ("valid_mask", "valid_sha256")):
            record[hash_key] = sha(record[key])
        seed_everything(17)
        bundle = dict(source_id="synthetic", image_sha256=record["image_sha256"],
                      windows=[(0, 74, 0, 74)], size=[74, 74], features=torch.randn(1, 1369, 1024))
        for architecture in ("linear", "mlp", "spatial"):
            config = dict(device="cpu", architecture=architecture, hidden=8, steps=2,
                          amp=False, target_size=37, threads=2, dice_weight=0.2)
            head, mean, std, info = fit([bundle], [record], 17, config, d/architecture)
            output = predict(bundle, head, mean, std, config)
            assert output["whole"].shape == (74, 74)
            assert np.isfinite(output["whole"]).all() and output["whole"].min() >= 0 and output["whole"].max() <= 1
            head2, mean2, std2, config2, _ = load_checkpoint(d/architecture/"head.pt", device="cpu")
            output2 = predict(bundle, head2, mean2, std2, config2)
            assert np.array_equal(output["whole"], output2["whole"])
            assert info["evaluation_labels_read"] is False
        try:
            _ordered_inputs([bundle], [dict(record, split="dev_holdout")])
        except ValueError:
            pass
        else:
            raise AssertionError("Development target accepted for training")
        record["mask_sha256"] = "changed"
        try:
            _load_training_targets(record, bundle, resolve_config({}))
        except ValueError:
            pass
        else:
            raise AssertionError("Changed source target accepted")
    return {"status": "passed", "checks": ["soft occupancy", "255 ignore", "valid footprint",
            "three architectures finite", "checkpoint prediction roundtrip", "training split guard", "source hash guard"]}


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
