"""Train the archived Chapter 3 head and export paired development predictions."""
import argparse
import importlib.util
import os
from pathlib import Path

from protocol import DATA, ENCODER, ENGINE, OUT, PLAN, data_index, read, sha, write


def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def training_record(row):
    import numpy as np
    from PIL import Image

    original = DATA / row["mask"]
    assert sha(original) == row["mask_sha256"]
    with Image.open(original) as im:
        array = np.asarray(im.convert("L"))
    assert np.all((array == 0) | (array == 255))
    # The archived engine needs 1 for annotated foreground and reserves 255 for void.
    target = (array == 255).astype("uint8")
    converted = OUT / "训练掩膜01" / row["species"] / (row["id"] + ".png")
    if converted.exists():
        with Image.open(converted) as im:
            assert np.array_equal(np.asarray(im), target)
    else:
        converted.parent.mkdir(parents=True, exist_ok=True)
        temp = converted.with_suffix(".tmp")
        Image.fromarray(target).save(temp, format="PNG")
        temp.replace(converted)
    return dict(id=row["id"], split="train", image=str(DATA / row["image"]),
                image_sha256=row["image_sha256"], mask=str(converted), mask_sha256=sha(converted),
                valid_mask=str(DATA / row["valid"]), valid_sha256=row["valid_sha256"])


def native_mask(whole, crops, policy, valid, minimum):
    import cv2
    import numpy as np

    alpha = policy["alpha"]
    prob = alpha * whole + (1 - alpha) * crops
    assert prob.shape == valid.shape and np.isfinite(prob).all()
    binary = (prob.astype("float64") >= policy["threshold"]) & valid
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype("uint8"), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def run(shard):
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    plan = read(PLAN)
    binding = sha(PLAN)
    for path, expected in plan["source_sha256"].items():
        assert sha(OUT.parents[1]/path) == expected, path
    idx = data_index()
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    encoder = import_source("archived_dinov3", ENCODER)
    engine = import_source("archived_strict_k_decoder", ENGINE)
    backbone = encoder.encoder("cuda")
    jobs = [j for j in plan["jobs"] if j["shard"] == shard]
    state = OUT / f"worker_gpu{shard}.json"
    completed = 0
    for species in dict.fromkeys(j["species"] for j in jobs):
        features, training = {}, {}
        for job in (j for j in jobs if j["species"] == species):
            k, arm = job["K"], job["arm"]
            dest = OUT / "模型与预测" / species / f"K{k}" / arm
            dest.mkdir(parents=True, exist_ok=True)
            task = dict(plan_sha256=binding, **job)
            if (dest / "task.json").exists():
                assert read(dest / "task.json") == task
            else:
                assert not (dest / "head.pt").exists()
                write(dest / "task.json", task)
            if (dest / "predictions.json").exists():
                assert read(dest / "predictions.json")["plan_sha256"] == binding
                completed += 1
                continue
            write(state, dict(status="training", species=species, K=k, arm=arm, completed=completed,
                              total=len(jobs), pid=os.getpid(), physical_gpu=shard))
            # Both arms and all K reuse exactly the same frozen image-only bundles.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            for i in job["training"] + job["dev"]:
                if i not in features:
                    r = idx[i]
                    image_record = dict(id=i, image=str(DATA / r["image"]), image_sha256=r["image_sha256"])
                    features[i], _, _ = encoder.build_or_read_cache(image_record, backbone, OUT / "冻结图像特征")
            records = []
            for i in job["training"]:
                if i not in training:
                    training[i] = training_record(idx[i])
                records.append(training[i])
            cfg = job["config"]
            if (dest / "head.pt").exists():
                head, mean, std, saved_cfg, info = engine.load_checkpoint(dest / "head.pt")
                assert saved_cfg == engine.resolve_config(cfg)
            else:
                head, mean, std, info = engine.fit([features[i] for i in job["training"]],
                                                   records, job["seed"], cfg, dest)
            assert info["training_ids"] == job["training"] and info["seed"] == job["seed"]
            assert info["steps"] == 800 and not info["evaluation_labels_read"]
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            hashes = {key: {} for key in job["policies"]}
            for i in job["dev"]:
                z = engine.predict(features[i], head, mean, std, cfg)
                whole, crops = (z[key].astype("float16").astype("float32") for key in ("whole", "crops"))
                valid_path = DATA / idx[i]["valid"]
                assert sha(valid_path) == idx[i]["valid_sha256"]
                with Image.open(valid_path) as im:
                    valid = np.asarray(im.convert("L")) > 0
                for policy_name, policy in job["policies"].items():
                    pred = native_mask(whole, crops, policy, valid, plan["minimum_four_connected_pixels"])
                    path = dest / policy_name / (i + ".png")
                    path.parent.mkdir(exist_ok=True)
                    temp = path.with_suffix(".tmp")
                    Image.fromarray(pred.astype("uint8") * 255).save(temp, format="PNG", compress_level=2)
                    temp.replace(path)
                    hashes[policy_name][i] = sha(path)
            write(dest / "predictions.json", dict(plan_sha256=binding, species=species, K=k, arm=arm,
                  checkpoint_sha256=sha(dest / "head.pt"), dev_ids=job["dev"], png_sha256=hashes,
                  training_ids=info["training_ids"], seed=info["seed"], initial_head_sha256=info["initial_head_sha256"]))
            completed += 1
            print(f"Completed GPU {shard}: {completed}/{len(jobs)} | {species} K{k} {arm}", flush=True)
        del features, training
    write(state, dict(status="complete", completed=completed, total=len(jobs), plan_sha256=binding))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run(args.gpu)
