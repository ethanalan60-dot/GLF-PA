"""Train official YOLO heads against the audited masks with a fixed update count."""
import argparse
import copy
import gc
import math
import os
import time
from pathlib import Path

from protocol import (BATCH, DATA, MASK_RATIO, MIN_REGION, MODELS, OBJECT_CONFIDENCES, OUT, PLAN,
                      PRIMARY, SEED, SIZE, STEPS, binding, destination, index, read, sha, write)


def mask_png(path):
    with Image.open(path) as im:
        a = np.array(im.convert("L"))
    assert np.all((a == 255) | (a == 0)), path
    return a > 0


def native_sample(row, read_target):
    path = DATA / row["image"]
    assert sha(path) == row["image_sha256"]
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"))
    valid_path = DATA / row["valid"]
    assert sha(valid_path) == row["valid_sha256"]
    valid = mask_png(valid_path)
    assert rgb.shape[:2] == valid.shape and valid.shape[0] == valid.shape[1]
    img = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    image = torch.from_numpy(img).permute(2, 0, 1).contiguous().cuda()
    if not read_target:
        return image, valid
    truth_path = DATA / row["mask"]
    assert sha(truth_path) == row["mask_sha256"]
    gt = mask_png(truth_path) & valid
    return image, gt, valid


def training_targets(row):
    image, gt, valid = native_sample(row, read_target=True)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(gt.astype("uint8"), connectivity=4)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= MIN_REGION)
    keep = keep[keep != 0]
    assert n > 1 and len(keep) and gt.any()
    proto_size = SIZE // MASK_RATIO
    dense = cv2.resize(ids, (proto_size, proto_size), interpolation=cv2.INTER_NEAREST_EXACT)
    present = np.intersect1d(keep, np.unique(dense))
    assert len(present)
    remap = np.zeros(n, "int32")
    remap[present] = np.arange(1, len(present)+1)
    dense = remap[dense]
    # The boxes enclose their raster regions. Only resize the target grid used by the native mask loss.
    left, top, width, height = stats[present, :4].astype("float32").T
    edge = np.column_stack((left, top, left+width, top+height)) / gt.shape[0]
    sem = np.where(valid, gt.astype("uint8"), np.uint8(255))
    sem = cv2.resize(sem, (proto_size, proto_size), interpolation=cv2.INTER_NEAREST_EXACT)
    return (image, torch.from_numpy(dense).cuda(), torch.from_numpy(edge).cuda(), torch.from_numpy(sem).cuda(),
            dict(native_regions=len(keep), retained_at_training_resolution=len(present),
                 discarded_lt256_pixels=int(stats[1:, cv2.CC_STAT_AREA][stats[1:, cv2.CC_STAT_AREA] < MIN_REGION].sum()),
                 valid_native_pixels=int(valid.sum())))


def orientation(tensor, turns, flip):
    tensor = torch.rot90(tensor, turns, (-2, -1))
    return tensor.flip((-1,)) if flip else tensor


def transform_boxes(boxes, turns, flip):
    x1, y1, x2, y2 = boxes.unbind(1)
    for _ in range(turns):
        x1, y1, x2, y2 = y1, 1-x2, y2, 1-x1
    if flip:
        x1, x2 = 1-x2, 1-x1
    return torch.stack(((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1), 1)


def training_batch(samples, picks, rng, task):
    images, masks, boxes, semantics, _ = zip(*(samples[j] for j in picks))
    turns, flip = int(rng.integers(4)), bool(rng.integers(2))
    img = orientation(torch.stack(images), turns, flip).float().div_(255)
    gain = torch.from_numpy(rng.uniform(.85, 1.15, (len(picks), 3, 1, 1)).astype("float32")).cuda()
    img = img.mul_(gain).clamp_(0, 1).contiguous(memory_format=torch.channels_last)
    if task == "semantic":
        return {"img": img, "semantic_mask": orientation(torch.stack(semantics), turns, flip).contiguous()}
    all_boxes = torch.cat(boxes)
    counts = [len(q) for q in boxes]
    labels = torch.zeros((sum(counts), 1), device="cuda")
    ids = torch.cat([torch.full((n,), p, device="cuda", dtype=torch.long) for p, n in enumerate(counts)])
    return {"img": img, "batch_idx": ids, "cls": labels, "bboxes": transform_boxes(all_boxes, turns, flip),
            "masks": orientation(torch.stack(masks), turns, flip).contiguous(),
            "sem_masks": torch.zeros((len(picks), SIZE//MASK_RATIO, SIZE//MASK_RATIO), dtype=torch.uint8, device="cuda")}


def epoch_shuffles(n, rng):
    while True:
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            yield order[start:start+BATCH]


def initialize(template, plan, task, steps):
    seed = plan["seed"]
    torch.manual_seed(seed)
    net = copy.deepcopy(template).to(device="cuda", memory_format=torch.channels_last)
    net.train()
    net.args = copy.copy(DEFAULT_CFG)
    net.args.overlap_mask = True
    net.args.epochs = steps
    net.args.data = ""
    net.names = {0: "target"}
    net.args.task = task
    return net


def build_template(model_name, cfg):
    model_type = SemanticSegmentationModel if cfg["task"] == "semantic" else SegmentationModel
    torch.manual_seed(SEED)
    released = YOLO(cfg["weight"], verbose=False)
    assert released.task == cfg["task"], (model_name, released.task)
    original = released.model
    trial = model_type(copy.deepcopy(original.yaml), ch=3, nc=1, verbose=False)
    if model_name == "YOLOv12s-seg":
        # Keep the authors' trained R-ELAN and QK/V projections rather than loading
        # them into the later Ultralytics fused-QKV/7x7-position variant.
        for i, layer in enumerate(original.model[:-1]):
            trial.model[i] = copy.deepcopy(layer)
        attention = [m for m in trial.modules() if isinstance(m, AAttn)]
        assert len(attention) == 8 and all(hasattr(m, "qk") and hasattr(m, "v") for m in attention)
        for m in attention:
            m.__class__ = Author12Attention
    saved = original.state_dict()
    current = trial.state_dict()
    assert set(saved) == set(current), (model_name, sorted(set(saved) ^ set(current)))
    missing = [k for k, v in current.items() if saved[k].shape != v.shape]
    last = f"model.{len(trial.model)-1}."
    assert missing and all(k.startswith(last) for k in missing), (model_name, missing)
    trial.load(original, verbose=False)
    return trial, dict(parameters=sum(p.numel() for p in trial.parameters()),
                       imported_tensors=len(current)-len(missing), reinitialized_tensors=missing,
                       native_head=type(trial.model[-1]).__name__,
                       dual_head=bool(getattr(trial.model[-1], "one2one_cv2", None) is not None))


def fit(template, samples, plan, task, steps, state=None):
    net = initialize(template, plan, task, steps)
    ema = ModelEMA(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"], fused=True)
    rng = np.random.default_rng(plan["seed"])
    shuffle = epoch_shuffles(len(samples), rng)
    trace = []
    started = time.perf_counter()
    warmup = min(plan["warmup_steps"], max(1,steps//4))
    for step in range(1, steps+1):
        if step <= warmup:
            mult = .1 + .9*step/warmup
        else:
            phase = (step-warmup)/max(steps-warmup, 1)
            final = plan["cosine_final_ratio"]
            mult = final + (1-final)*(1+math.cos(math.pi*phase))/2
        for group in optimizer.param_groups:
            group["lr"] = plan["lr"] * mult
        batch = training_batch(samples, next(shuffle), rng, task)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vector, components = net.loss(batch)
            loss = vector.sum() / BATCH
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=False, foreach=True)
        optimizer.step()
        ema.update(net)
        if hasattr(net.criterion, "update"):
            net.criterion.update()
        if step in (1, steps) or step % 50 == 0:
            if not bool(torch.isfinite(loss) & torch.isfinite(grad_norm)):
                raise FloatingPointError(f"Nonfinite model at step {step}")
            info = {"step":step, "loss":float(loss.detach()), "grad_norm":float(grad_norm),
                    "seconds":time.perf_counter()-started}
            trace.append(info)
            if state:
                write(state[0], dict(**state[1], **info, status="training"))
    torch.cuda.synchronize()
    assert ema.updates == steps
    assert all(bool(torch.isfinite(t).all()) for t in ema.ema.state_dict().values() if t.is_floating_point())
    return ema.ema.eval(), trace


def infer(model, task, image, shape, plan):
    with torch.inference_mode():
        x = image[None].float().div_(255).contiguous(memory_format=torch.channels_last)
        result = model(x)
        if task == "semantic":
            z = result[0] if isinstance(result, (tuple, list)) else result
            assert z.ndim == 4 and z.shape[:2] == (1, 1) and torch.isfinite(z).all()
            score = torch.nn.functional.interpolate(z.float(), size=shape, mode="bilinear", align_corners=False)[0,0]
            return {PRIMARY: (score >= 0).cpu().numpy()}, None
        decoded, proto = result[0]
        assert proto.ndim == 4 and torch.isfinite(decoded).all() and torch.isfinite(proto).all()
        kept, = non_max_suppression(decoded, conf_thres=min(OBJECT_CONFIDENCES), iou_thres=plan["instance_nms_iou"],
                                   nc=1, max_det=plan["max_det"], end2end=model.end2end)
        boxes = kept[:, :4].clone()
        ops.scale_boxes((SIZE, SIZE), boxes, shape)
        confidence_map = torch.zeros(shape, device="cuda", dtype=torch.float32)
        for det, bb in zip(kept.split(12), boxes.split(12)):
            if len(det):
                native = ops.process_mask_native(proto[0], det[:,6:], bb, shape).bool()
                confidence_map = torch.maximum(confidence_map, torch.where(native,det[:,4,None,None],0).amax(0))
        return {f"{c:.2f}": (confidence_map > c).cpu().numpy() for c in OBJECT_CONFIDENCES}, int(len(kept))


def postprocess(pred, valid):
    assert pred.shape == valid.shape
    px = pred & valid
    _, ids, stats, _ = cv2.connectedComponentsWithStats(px.astype("uint8"), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= MIN_REGION
    keep[0] = False
    return keep[ids]


def save_checkpoint(path, model, info):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    state = {key: v.detach().cpu() for key, v in model.state_dict().items()}
    torch.save({"state_dict":state,"metadata":info,"yaml":model.yaml},temp)
    temp.replace(path)


def run_task(plan, task, idx, template, architecture, cached, state, attempt):
    dest = destination(task)
    plan_sha = sha(PLAN)
    if (dest/"完整预测.json").exists():
        result = read(dest/"完整预测.json")
        assert result["protocol_sha256"]==plan_sha and result["task"]==task
        return
    # Keep any interrupted attempt. Publish output handles through the completion manifest.
    run_dir = dest/f"attempt{attempt}"
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    phase = plan["models"][task["model"]]["task"]
    stem = dict(model=task["model"], species=task["species"], K=task["K"], physical_gpu=task["gpu"])
    write(state, dict(**stem, status="loading_training_inputs", step=0, seconds=0))
    for i in task["support"]:
        if i not in cached:
            cached[i]=training_targets(idx[i])
    train = [cached[i] for i in task["support"]]
    torch.cuda.reset_peak_memory_stats()
    model, trace = fit(template, train, plan, phase, plan["steps"], (state,stem))
    meta = dict(task=task, training=trace, retained_masks={i:s[-1] for i,s in zip(task["support"],train)},
                architecture=architecture, model_task=phase, protocol_sha256=plan_sha, torch=torch.__version__,
                ultralytics=ultralytics.__version__, training_steps=plan["steps"])
    checkpoint = run_dir/"model.pt"
    save_checkpoint(checkpoint, model, meta)
    write(state, dict(**stem, status="predicting", step=plan["steps"], seconds=time.perf_counter()-started))
    files = {}
    for i in task["dev"]:
        image, valid = native_sample(idx[i],read_target=False)
        raw, detected = infer(model, phase, image, valid.shape, plan)
        files[i] = {"detected_at_min_conf":detected, "masks":{}}
        for policy, pixels in raw.items():
            path = run_dir/policy/(i+".png")
            path.parent.mkdir(exist_ok=True)
            tmp=path.with_suffix(".tmp")
            Image.fromarray(postprocess(pixels,valid).astype("uint8")*255).save(tmp,format="PNG",compress_level=2)
            tmp.replace(path)
            files[i]["masks"][policy]=sha(path)
    meta.update(checkpoint_sha256=sha(checkpoint), attempt=attempt, predictions=files,
                seconds=time.perf_counter()-started, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write(dest/"完整预测.json",meta)
    print(f"{task['model']} | {task['species']} K{task['K']} | {meta['seconds']:.1f}s",flush=True)


def worker(args):
    plan = binding()
    idx = index()
    state=OUT/f"状态_GPU{args.gpu}_阶段{args.stage}.json"
    jobs=[t for t in plan["tasks"] if t["stage"]==args.stage and t["gpu"]==args.gpu]
    assert len(jobs)==45
    templates={}
    for name in dict.fromkeys(j["model"] for j in jobs):
        cfg = plan["models"][name]
        assert sha(cfg["weight"])==cfg["sha256"]
        templates[name]=build_template(name,cfg)
    if args.smoke:
        for name,(template,details) in templates.items():
            task = next(r for r in jobs if r["model"]==name and r["K"]==4)
            start=time.perf_counter()
            phase=plan["models"][name]["task"]
            train=[training_targets(idx[i]) for i in task["support"]]
            model, trace=fit(template,train,plan,phase,args.smoke)
            image, valid=native_sample(idx[task["dev"][0]],read_target=False)
            z,_=infer(model,phase,image,valid.shape,plan)
            assert all(s.shape==valid.shape for s in z.values())
            print("smoke",name,details["native_head"],details["imported_tensors"],trace[-1]["loss"],
                  f"{time.perf_counter()-start:.1f}s",flush=True)
        return
    completed=0
    for model_name,(template,architecture) in templates.items():
        for species in dict.fromkeys(t["species"] for t in jobs if t["model"]==model_name):
            cached={}
            for t in (t for t in jobs if t["model"]==model_name and t["species"]==species):
                run_task(plan,t,idx,template,architecture,cached,state,args.attempt)
                completed+=1
            del cached
        gc.collect()
        torch.cuda.empty_cache()
    write(state,dict(status="complete",completed=completed,total=len(jobs),protocol_sha256=sha(PLAN)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("gpu",type=int,choices=(0,1))
    parser.add_argument("stage",type=int,choices=(1,2))
    parser.add_argument("--smoke",type=int,default=0)
    parser.add_argument("--attempt",type=int,default=1)
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    os.environ.setdefault("YOLO_AUTOINSTALL","false")
    os.environ.setdefault("YOLO_CONFIG_DIR",str(OUT/"运行配置"/f"gpu{args.gpu}"))
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.nn.tasks import SegmentationModel, SemanticSegmentationModel
    from ultralytics.nn.modules.block import AAttn
    from ultralytics.utils import DEFAULT_CFG, ops
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.torch_utils import ModelEMA

    class Author12Attention(AAttn):
        """Author's split QK/V, area partition and positional branch with PyTorch SDPA."""
        def forward(self, x):
            b,c,h,w = x.shape
            area, heads, d = self.area, self.num_heads, self.head_dim
            n = h*w//area
            qk = self.qk(x).flatten(2).transpose(1,2).reshape(b*area,n,2*c)
            q,k = qk.split(c,dim=-1)
            v = self.v(x)
            position = self.pe(v)
            v = v.flatten(2).transpose(1,2).reshape(b*area,n,c)
            q,k,v = (t.reshape(b*area,n,heads,d).transpose(1,2).contiguous() for t in (q,k,v))
            z = torch.nn.functional.scaled_dot_product_attention(q,k,v)
            z = z.transpose(1,2).reshape(b,h,w,c).permute(0,3,1,2)
            return self.proj(z+position)

    assert ultralytics.__version__ == "8.4.203"
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    cv2.setNumThreads(1)
    worker(args)
