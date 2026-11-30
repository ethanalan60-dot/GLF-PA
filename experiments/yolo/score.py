"""Verify the archived predictions and score their unions on the previous split."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from protocol import (BASELINE, BUDGETS, CHAPTER, DATA, MIN_REGION, MODELS, OBJECT_CONFIDENCES,
                      OUT, PLAN, PRIMARY, binding, csv_rows, destination, index, read, sha, write)


PRIOR = ("DINOv2", "DINOv3", "chapter31", "UNet-R34", "DeepLabV3-R50")
NAMES = {"chapter31":"图 3-1", "UNet-R34":"U-Net R34", "DeepLabV3-R50":"DeepLabV3 R50"}
METRICS = {"iou":"IoU(%)", "precision":"精确率(%)", "recall":"召回率(%)", "dice":"Dice(%)"}


def save_table(file, records):
    dest = OUT/file
    assert records
    stage = dest.with_suffix(".tmp")
    with stage.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    stage.replace(dest)


def binary(file):
    with Image.open(file) as im:
        a = np.array(im.convert("L"))
    assert ((a==0)|(a==255)).all(),file
    return a>0


def truth_for(ids, idx):
    truth = {}
    for i in ids:
        r = idx[i]
        valid,mask = DATA/r["valid"], DATA/r["mask"]
        assert sha(valid)==r["valid_sha256"] and sha(mask)==r["mask_sha256"]
        v = binary(valid)
        g = binary(mask)&v
        assert g.any()
        truth[i]=(g,v,int(g.sum()),int(v.sum()))
    return truth


def metrics(tp,fp,fn,tn):
    return dict(iou=tp/max(1,tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                dice=2*tp/max(1,2*tp+fp+fn),background_fpr=fp/max(1,fp+tn))


def summarize(images):
    return metrics(*(sum(r[key] for r in images) for key in ("tp","fp","fn","tn")))


def score_task(task, plan, plan_sha, truth):
    dest=destination(task)
    entry_file=dest/"完整预测.json"
    completed=read(entry_file)
    assert completed["protocol_sha256"]==plan_sha and completed["task"]==task
    assert completed["training_steps"]==plan["steps"]
    assert completed["training"][-1]["step"]==plan["steps"]
    assert completed["ultralytics"]==plan["ultralytics"]
    assert list(completed["predictions"])==task["dev"] and list(completed["retained_masks"])==task["support"]
    run_dir=dest/f"attempt{completed['attempt']}"
    assert sha(run_dir/"model.pt")==completed["checkpoint_sha256"]
    semantic=plan["models"][task["model"]]["task"]=="semantic"
    expected_policy={PRIMARY} if semantic else {f"{c:.2f}" for c in OBJECT_CONFIDENCES}
    out=defaultdict(list)
    for i in task["dev"]:
        gt,v,positive,valid_area=truth[i]
        files=completed["predictions"][i]["masks"]
        assert set(files)==expected_policy
        sizes={}
        masks={}
        for policy,digest in files.items():
            path=run_dir/policy/(i+".png")
            assert sha(path)==digest
            pred=binary(path)
            assert pred.shape==gt.shape and not (pred&~v).any()
            _,_,regions,_=cv2.connectedComponentsWithStats(pred.astype("uint8"),connectivity=4)
            assert (regions[1:,cv2.CC_STAT_AREA]>=MIN_REGION).all(),path
            pixels=int(pred.sum())
            tp=int((pred&gt).sum())
            fp,fn=pixels-tp,positive-tp
            tn=valid_area-tp-fp-fn
            assert tn>=0
            sizes[policy]=pixels
            masks[policy]=pred
            out[policy].append(dict(id=i,tp=tp,fp=fp,fn=fn,tn=tn,**metrics(tp,fp,fn,tn)))
        if not semantic:
            assert sizes["0.10"]>=sizes["0.25"]>=sizes["0.50"]
            assert not (masks["0.50"]&~masks["0.25"]).any() and not (masks["0.25"]&~masks["0.10"]).any()
    return dict(model=task["model"],species=task["species"],K=task["K"],support=task["support"],
                dev=task["dev"],task=completed["model_task"],attempt=completed["attempt"],
                seconds=completed["seconds"],peak_gpu_bytes=completed["peak_gpu_bytes"],
                final_train_loss=completed["training"][-1]["loss"],architecture=completed["architecture"],
                prediction_manifest_sha256=sha(entry_file),masks=str(run_dir.relative_to(OUT)),scores={p:summarize(s) for p,s in out.items()},
                by_image=dict(out))


def load_prior(plan, truth):
    original=read(BASELINE/"比较协议.json")["物种"]
    chapter=read(CHAPTER/"results/verified_summary.json")
    assert chapter["plan_sha256"]==sha(CHAPTER/"plan.json")
    chapter_rows={(r["species"],r["K"]):r for r in chapter["per_species"]}
    chapter_counts=defaultdict(dict)
    for r in csv_rows(CHAPTER/"results/逐图像素计数.csv"):
        chapter_counts[r["物种"],int(r["训练张数"]),r["预测版本"]][r["切片"]]=r
    options={(t["species"],t["K"]):t for t in read(CHAPTER/"plan.json")["jobs"] if t["primary"]}
    prior=[]
    for n,split in original.items():
        ids=split["开发集"]
        for k in BUDGETS:
            support=split["训练集"][str(k)]
            for model in PRIOR:
                if model=="chapter31":
                    arm=options[n,k]
                    assert arm["training"]==support and arm["dev"]==ids
                    path=CHAPTER/"模型与预测"/n/f"K{k}"/arm["arm"]/"fixed"
                    counts=chapter_counts[n,k,arm["arm"]]
                    source=chapter_rows[n,k]["selected"]
                    reported=(source["iou"],source["precision"],source["recall"])
                else:
                    path=BASELINE/model/n/f"K{k}"
                    source=read(path/"result.json")
                    assert source["seed"]==plan["seed"] and source["support"]==support and source["dev"]==ids
                    counts={r["id"]:r for r in source["counts"]}
                    reported=(source["IoU"],source["precision"],source["recall"])
                entries=[]
                for i in ids:
                    tp,fp,fn=(int(counts[i][key]) for key in ("tp","fp","fn"))
                    _,_,positive,valid_area=truth[i]
                    tn=valid_area-tp-fp-fn
                    assert tp+fn==positive and tn>=0
                    entries.append(dict(id=i,tp=tp,fp=fp,fn=fn,tn=tn,**metrics(tp,fp,fn,tn)))
                est=summarize(entries)
                assert all(abs(est[key]-value)<1e-12 for key,value in zip(("iou","precision","recall"),reported))
                prior.append(dict(model=model,species=n,K=k,support=support,dev=ids,scores={PRIMARY:est},
                                  by_image={PRIMARY:entries},task="prior",masks=str(path)))
    assert len(prior)==150
    return prior


def averages(records):
    macro=[]
    for model in (*MODELS,*PRIOR):
        for k in BUDGETS:
            selected=[r["scores"][PRIMARY] for r in records if r["model"]==model and r["K"]==k]
            assert len(selected)==10
            macro.append(dict(model=model,K=k,**{key:mean(r[key] for r in selected) for key in selected[0]}))
    return macro


def main():
    cv2.setNumThreads(1)
    plan,plan_sha,idx=binding(),sha(PLAN),index()
    for gpu in (0,1):
        for stage in (1,2):
            state=read(OUT/f"状态_GPU{gpu}_阶段{stage}.json")
            assert state["status"]=="complete" and state["completed"]==state["total"]==45
            assert state["protocol_sha256"]==plan_sha
    dev=sorted({i for t in plan["tasks"] for i in t["dev"]})
    assert len(dev)==116
    truth=truth_for(dev,idx)
    with ThreadPoolExecutor(6) as pool:
        yolo=list(pool.map(lambda t:score_task(t,plan,plan_sha,truth),plan["tasks"]))
    prior=load_prior(plan,truth)
    joined=yolo+prior
    assert len(joined)==330
    main_count=sum(len(r["by_image"][PRIMARY]) for r in yolo)
    sensitivity_count=sum(len(rows) for r in yolo for key,rows in r["by_image"].items() if key!=PRIMARY)
    assert main_count==2088 and sensitivity_count==3480
    macro=averages(joined)
    def values(r):
        return {label:r[key]*100 for key,label in METRICS.items()}
    save_table("十一模型宏平均.csv",[
        {"模型":NAMES.get(r["model"],r["model"]),"训练张数":r["K"],"物种数":10,**values(r)} for r in macro])
    save_table("十一模型逐物种.csv",[
        {"物种":r["species"],"模型":NAMES.get(r["model"],r["model"]),"训练张数":r["K"],"开发图数":len(r["dev"]),
         **values(r["scores"][PRIMARY])} for r in joined])
    save_table("YOLO实例置信度敏感性.csv",[
        {"模型":model,"训练张数":k,"实例置信度":policy,"物种数":len(group),
         **{label:100*mean(r[key] for r in group) for key,label in METRICS.items()}}
        for model,cfg in plan["models"].items() if cfg["task"]=="segment" for k in BUDGETS
        for policy in ("0.10","0.25","0.50")
        for group in [[r["scores"][policy] for r in yolo if r["model"]==model and r["K"]==k]]])
    save_table("YOLO逐图计数.csv",[
        {"物种":r["species"],"模型":r["model"],"训练张数":r["K"],
         "实例置信度":p if r["task"]=="segment" else "", "切片":c["id"],
         **{key:c[key] for key in ("tp","fp","fn","tn")}, **values(c)}
        for r in yolo for p,series in r["by_image"].items() for c in series])
    write(OUT/"完整结果.json",dict(protocol_sha256=plan_sha,fits=len(yolo),dev_images=len(dev),seed=plan["seed"],
          main_predictions_checked=main_count,sensitivity_predictions_checked=sensitivity_count,
          previous_rows_reused=len(prior),macro=macro,runs=joined))
    for model in (*MODELS,*PRIOR):
        print(model, *(f"{r['iou']*100:.3f}" for r in macro if r["model"]==model),flush=True)
    print(f"Scored {len(yolo)} fits and {main_count+sensitivity_count} native masks on {len(dev)} development cuts",flush=True)


if __name__=="__main__":
    main()
