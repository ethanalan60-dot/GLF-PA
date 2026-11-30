import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[1]
DATA = PROJECT / "dataset"
ENGINE = PROJECT / "models/decoder_engine.py"
ENCODER = PROJECT / "models/dinov3_encoder.py"
PLAN = OUT / "plan.json"
def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def data_index():
    with (DATA / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    idx = {r["id"]: r for r in rows}
    assert len(idx) == len(rows) == 1101
    return idx


