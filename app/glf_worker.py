"""Offline GLF-PA inference worker. The desktop exchanges UTF-8 JSON over stdout."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from safetensors.torch import load_file

from annotations import write_annotation


class Cancelled(Exception):
    pass


def emit(**message):
    print(json.dumps(message, ensure_ascii=True), flush=True)


def read_json(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def choose_device(mode):
    if mode not in {"auto", "cuda", "cpu"}:
        raise ValueError("无法识别所选计算设备")
    if mode == "cpu":
        return "cpu"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False):
        return "cuda"
    if mode == "cuda":
        raise RuntimeError("此 GPU 或驱动无法运行 BF16 推理。请选择 CPU 或自动模式。")
    return "cpu"


def can_retry_on_cpu(mode, device, error):
    if mode != "auto" or device != "cuda":
        return False
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return any(word in message for word in ("cuda", "cudnn", "cublas", "no kernel image", "bfloat16"))


def read_image(record):
    with Image.open(record["image"]) as opened:
        image = ImageOps.exif_transpose(opened)
        if "A" in image.getbands() or "transparency" in image.info:
            valid = np.asarray(image.convert("RGBA").getchannel("A")) > 0
        else:
            valid = np.ones((image.height, image.width), dtype=bool)
        rgb = np.asarray(image.convert("RGB"))
    if record.get("valid"):
        with Image.open(record["valid"]) as mask:
            supplied = np.asarray(ImageOps.exif_transpose(mask).convert("L")) > 0
        if supplied.shape != valid.shape:
            raise ValueError(f"有效区尺寸与图像不一致：{Path(record['image']).name}")
        valid &= supplied
    return rgb, valid


class Predictor:
    def __init__(self, model_dir, device):
        model_dir = Path(model_dir).resolve()
        self.directory = model_dir
        self.catalog = read_json(model_dir / "catalog.json")
        sys.path.insert(0, str(model_dir))
        import decoder_engine
        import dinov3_encoder
        from native_mask import native_mask

        self.encoder, self.decoder, self.native_mask = dinov3_encoder, decoder_engine, native_mask
        self.device = device
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        cv2.setNumThreads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.backbone = self.encoder.encoder(device)

    def head(self, species, budget):
        entry = self.catalog["species"][species][str(budget)]
        file = self.directory / entry["file"]
        if self.encoder.sha256(file) != entry["sha256"]:
            raise ValueError(f"预测头校验失败：{species} K{budget}")
        state = load_file(str(file))
        mean, std = state.pop("mean"), state.pop("std")
        cfg = entry["config"]
        head = self.decoder.build_head(cfg).to(device=self.device, memory_format=torch.channels_last)
        head.load_state_dict(state, strict=True)
        return (head.eval(), mean, std, cfg), entry

    @torch.inference_mode()
    def features(self, rgb, progress):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        windows = self.encoder.windows_for_size(*rgb.shape[:2])
        encoded = []
        for i, (y0, y1, x0, x1) in enumerate(windows):
            progress(i + 1, len(windows))
            encoded.append(self.encoder.features(self.backbone, rgb[y0:y1, x0:x1]).cpu().half())
        return {"size": list(rgb.shape[:2]), "windows": windows, "features": torch.stack(encoded)}

    def mask(self, features, head, valid):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        probabilities = self.decoder.predict(features, *head)
        whole, crops = (probabilities[k].astype(np.float16).astype(np.float32) for k in ("whole", "crops"))
        return self.native_mask(whole, crops, self.catalog, valid, self.catalog["minimum"])


def run_batch(request, models, cancel_file):
    def check_cancel():
        if cancel_file.exists():
            raise Cancelled()

    images, species, budget = request["images"], request["species"], request["budget"]
    if not images:
        raise ValueError("请先选择要标注的图像")
    dest = Path(request["destination"]).resolve()
    if dest.exists():
        raise FileExistsError(f"输出目录已存在：{dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    check_cancel()
    mode = request.get("device", "auto")
    device = choose_device(mode)

    def load(target, reason=None):
        check_cancel()
        emit(event="loading", device=target, reason=reason)
        model = Predictor(models, target)
        params, info = model.head(species, budget)
        return model, params, info

    fallback = "当前 GPU 无法完成此任务，转用 CPU"
    try:
        predictor, head, entry = load(device)
    except RuntimeError as error:
        if not can_retry_on_cpu(mode, device, error):
            raise
        predictor = None
    if predictor is None:
        predictor, head, entry = load("cpu", fallback)
    rows = []
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".glf-pa-") as temporary:
        out = Path(temporary) / "result"
        for sub in ("images", "predictions", "valid"):
            (out / sub).mkdir(parents=True)
        for index, record in enumerate(images, 1):
            check_cancel()
            source = Path(record["image"])
            def progress(view, views):
                check_cancel()
                emit(event="progress", index=index, total=len(images), view=view, views=views,
                     image=source.name, device=predictor.device)
            rgb, valid = read_image(record)
            try:
                prediction = predictor.mask(predictor.features(rgb, progress), head, valid)
            except RuntimeError as error:
                if not can_retry_on_cpu(mode, predictor.device, error):
                    raise
                retry_cpu = True
            else:
                retry_cpu = False
            if retry_cpu:
                del head, predictor
                predictor, head, entry = load("cpu", fallback)
                prediction = predictor.mask(predictor.features(rgb, progress), head, valid)
            check_cancel()
            stem = f"{index:04d}_{source.stem[:60]}"
            image_file = Path("images") / (stem + ".png")
            ann_file = image_file.with_suffix(".json")
            pred_file = Path("predictions") / f"{index:04d}.png"
            valid_file = Path("valid") / f"{index:04d}.png"
            Image.fromarray(rgb).save(out / image_file, compress_level=2)
            Image.fromarray(prediction.astype("uint8") * 255).save(out / pred_file)
            Image.fromarray(valid.astype("uint8") * 255).save(out / valid_file)
            provenance = {"species": species, "budget": budget, "device": predictor.device,
                          "head_sha256": entry["original_sha256"]}
            write_annotation(out / ann_file, image_file.name, prediction, species, provenance)
            rows.append({"name": source.name, "image": image_file.as_posix(),
                         "valid": valid_file.as_posix(), "prediction": pred_file.as_posix(),
                         "annotation": ann_file.as_posix(), "device": predictor.device})
        payload = {"species": species, "budget": budget, "images": rows,
                   "head_sha256": entry["original_sha256"], "protocol_sha256": predictor.catalog["protocol_sha256"]}
        (out / "batch.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")
        check_cancel()
        out.rename(dest)
    emit(event="complete", manifest=str(dest / "batch.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("request", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("cancel_file", type=Path)
    args = p.parse_args()
    try:
        run_batch(read_json(args.request), args.models, args.cancel_file)
    except Cancelled:
        emit(event="cancelled")
        return 2
    except Exception as error:
        emit(event="error", message=str(error) or type(error).__name__)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
