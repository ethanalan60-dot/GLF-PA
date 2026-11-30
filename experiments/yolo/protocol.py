"""Freeze the original ten-species split and the YOLO transfer recipes."""
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "dataset"
BASELINE = OUT.parent / "baselines"
CHAPTER = OUT.parent / "teacher"
PLAN = OUT / "实验协议.json"
SEED, SIZE, STEPS, BATCH = 731, 640, 300, 4
MIN_REGION, MASK_RATIO = 256, 4
BUDGETS = (4, 8, 16)
OBJECT_CONFIDENCES = (0.10, 0.25, 0.50)
PRIMARY = "0.25"
MODELS = {
    "YOLOv8s-seg": ("yolov8s-seg.pt", "segment", 1),
    "YOLOv9c-seg": ("yolov9c-seg.pt", "segment", 1),
    "YOLO11s-seg": ("yolo11s-seg.pt", "segment", 1),
    "YOLOv12s-seg": ("yolov12s-seg.pt", "segment", 2),
    "YOLO26s-seg": ("yolo26s-seg.pt", "segment", 2),
    "YOLO26s-sem": ("yolo26s-sem-ade20k.pt", "semantic", 2),
}


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    for attempt in range(6):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.04 * (attempt + 1))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def index():
    rows = csv_rows(DATA / "manifest.csv")
    idx = {r["id"]: r for r in rows}
    assert len(idx) == len(rows) == 1101
    return idx


def binding():
    plan = read(PLAN)
    assert sha(DATA / "manifest.csv") == plan["dataset_sha256"]
    assert sha(BASELINE / "比较协议.json") == plan["split_sha256"]
    for path, digest in plan["code"].items():
        assert sha(OUT / path) == digest, path
    for model in plan["models"].values():
        model["weight"] = str(OUT / "weights" / model["weight"])
    return plan


def destination(task):
    return OUT / "模型预测" / task["model"] / task["species"] / f"K{task['K']}"


