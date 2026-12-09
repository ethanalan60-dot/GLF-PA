"""Local model catalog, image-only footprints and the two supported decoder heads."""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import decoder_engine
import dinov3_encoder
import readouts

BASE = Path(__file__).resolve().parent
ENCODER = BASE / "dinov3_encoder.py"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def footprint(row, table_dir, image_path, cache):
    """Use the declared observation footprint, or derive it from source alpha or the full native raster."""
    if row.get("valid", "").strip():
        return (table_dir / row["valid"]).resolve(strict=True)
    # Bind the derived footprint to the RGB(A) source bytes, not a mutable filename or data label.
    dest = cache / "footprints" / (sha(image_path) + ".png")
    with Image.open(image_path) as im:
        alpha = (np.asarray(im.convert("RGBA"))[...,3] > 0).astype(np.uint8)*255
    if dest.exists():
        with Image.open(dest) as im:
            if not np.array_equal(np.asarray(im.convert("L")), alpha):
                raise ValueError(f"Cached footprint differs from original alpha: {image_path}")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
        Image.fromarray(alpha).save(tmp, format="PNG")
        tmp.replace(dest)
    return dest


def require_tile(image_path):
    with Image.open(image_path) as im:
        if im.size != (1024,1024):
            raise ValueError(f"Expected a native 1024 x 1024 survey tile: {image_path}")


class CoverageReader:
    def __init__(self):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        self.catalog = read(BASE / "models.json")
        self.plan = {"jobs": self.catalog["models"]}
        self.engine = decoder_engine
        self.selections = {(j["species"],j["K"]):tuple(j["readout"]) for j in self.plan["jobs"]}
        self.scope = {"Guide":readouts.Guide, "pool_direct":readouts.pool_direct, "direct_maps":readouts.direct_maps}

    def head(self,job,seed):
        path=BASE/job["strong_path"]
        if sha(path)!=job["strong_sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        h,mean,std,cfg,info=self.engine.load_checkpoint(path)
        if info["training_ids"]!=job["training"] or info["steps"]!=800 or info["seed"]!=seed:
            raise ValueError(f"Training provenance differs from the catalog: {path}")
        return (h,mean,std,cfg),path

    def logits(self, bundle, model):
        if not isinstance(model,dict):
            h,mean,std,cfg=model
            x=bundle["features"].to("cuda",dtype=torch.float32)
            x=((x-mean)/std).clamp(-10,10).transpose(1,2).reshape(-1,1024,37,37)
            x=x.contiguous(memory_format=torch.channels_last)
            with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16,enabled=cfg["amp"]):
                return h(x).detach().float()
        x=bundle["features"].to("cuda",dtype=torch.float32).index_select(-1,model["channels"].cuda())
        coef=(model["coef"]/model["std"]).cuda()
        bias=(model["intercept"]-(model["mean"]*model["coef"]/model["std"]).sum()).cuda()
        with torch.inference_mode():
            saved=torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32=False
                p=(x@coef+bias).clamp(0,1).reshape(-1,1,37,37)
            finally:
                torch.backends.cuda.matmul.allow_tf32=saved
        return torch.logit(p)
