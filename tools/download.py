"""Download the published inputs and verify their SHA-256 checksums."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import ssl
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/ethanalan60-dot/GLF-PA/releases/download/dataset-v1.0"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, path, sha):
    if path.exists() and digest(path) == sha:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GLF-PA-dataset"})
        try:
            import truststore
        except ImportError:
            context = ssl.create_default_context()
        else:
            context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with urllib.request.urlopen(req, timeout=120, context=context) as response, temp_path.open("wb") as target:
            shutil.copyfileobj(response, target, 2**20)
        if digest(temp_path) != sha:
            raise ValueError(f"Checksum mismatch for {path.name}")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def extract_archive(archive, dest):
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            parts = PurePosixPath(entry.filename)
            target = (dest / parts).resolve()
            if parts.is_absolute() or not target.is_relative_to(dest):
                raise ValueError(f"Unexpected archive member {entry.filename}")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as src, tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    shutil.copyfileobj(src, out)
                except BaseException:
                    out.close()
                    tmp.unlink(missing_ok=True)
                    raise
            tmp.replace(target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("dataset", "backbone", "yolo", "figures", "transfer"))
    p.add_argument("--species", help="Download one species archive")
    p.add_argument("--cache", type=Path, default=ROOT/".downloads")
    a = p.parse_args()
    if a.what == "dataset":
        assets = json.loads((ROOT/"dataset/assets.json").read_text("utf-8"))
        chosen = [x for x in assets if not a.species or x["species"] == a.species]
        if not chosen:
            p.error("Unknown species")
        for entry in chosen:
            path = fetch(f"{RELEASE}/{entry['file']}", a.cache/entry["file"], entry["sha256"])
            extract_archive(path, ROOT/"dataset")
            print(entry["species"], entry["tiles"])
    elif a.what in ("figures", "transfer"):
        manifest = "paper/assets.json" if a.what == "figures" else "experiments/transfer/assets.json"
        entry = json.loads((ROOT/manifest).read_text("utf-8"))
        path = fetch(f"{RELEASE}/{entry['file']}", a.cache/entry["file"], entry["sha256"])
        extract_archive(path, ROOT)
        print(entry["files"], "figure and experiment inputs")
    elif a.what == "backbone":
        spec = json.loads((ROOT/"models/dinov3_weights_manifest.json").read_text("utf-8-sig"))
        for item in spec["artifacts"]:
            dest = ROOT/"models/weights/dinov3_vitl16_lvd1689m"/item["file"]
            fetch(item["source"], dest, item["sha256"])
            print(dest.name)
    else:
        path = ROOT/"experiments/yolo"
        spec = json.loads((path/"实验协议.json").read_text("utf-8-sig"))
        for model in spec["models"].values():
            fetch(model["url"], path/"weights"/model["weight"], model["sha256"])


if __name__ == "__main__":
    main()
