"""Refit the matched K16 hard head and score global, local and fused views."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
TEACHER = HERE.parent / "teacher"
sys.path.insert(0, str(TEACHER))
from protocol import DATA, ENGINE, PLAN, data_index, read
from run import import_source, native_mask, training_record


def main():
    index = data_index()
    jobs = read(PLAN)["jobs"]
    pilot = {"狐尾藻", "飞机草", "刺萼龙葵", "加拿大一枝黄花"}
    records = []
    for job in jobs:
        sp = job["species"]
        if not (job["primary"] and job["K"] == 16 and sp in pilot):
            continue
        ids = job["training"]
        bundles = {i: torch.load(TEACHER / "冻结图像特征" / (i + ".pt"), map_location="cpu", weights_only=False)
                   for i in ids + job["dev"]}
        soft = TEACHER / "模型与预测" / sp / "K16" / job["arm"] / "head.pt"
        for condition in ["soft", "hard"]:
            engine = import_source("decoder", ENGINE)
            checkpoint = soft
            if condition == "hard":
                coverage = engine.targets_for_windows
                def binary_target(*args):
                    t, valid, grid = coverage(*args)
                    return (t >= .5).to(t.dtype), valid, grid
                engine.targets_for_windows = binary_target
                folder = HERE / "runs" / sp
                checkpoint = folder / "head.pt"
                if not checkpoint.exists():
                    engine.fit([bundles[i] for i in ids], [training_record(index[i]) for i in ids],
                               job["seed"], job["config"], folder)
            head, mean, std, config, info = engine.load_checkpoint(checkpoint)
            assert info["training_ids"] == ids
            for i in job["dev"]:
                z = engine.predict(bundles[i], head, mean, std, config)
                whole, local = [z[key].astype(np.float16).astype(np.float32) for key in ("whole", "crops")]
                with Image.open(DATA/index[i]["valid"]) as img: valid = np.asarray(img.convert("L")) > 0
                with Image.open(DATA/index[i]["mask"]) as img: gt = (np.asarray(img.convert("L")) > 0) & valid
                for view, alpha in [("global", 1.), ("local", 0.), ("fusion", .5)]:
                    p = native_mask(whole, local, {"alpha": alpha, "threshold": .5}, valid, 256)
                    records.append((sp, i, condition, view, int((p & gt).sum()), int((p & ~gt).sum()), int((~p & gt).sum())))
    with (HERE / "refit_counts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("species", "image_id", "condition", "view", "tp", "fp", "fn"))
        writer.writerows(records)


if __name__ == "__main__":
    main()
