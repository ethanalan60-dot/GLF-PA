"""Paired students. Identical inputs, data order, augmentation and training for both label sources."""
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
OLD=OUT.parent/'baselines'
sys.path.insert(0,str(OLD))
import compare

SEEDS=(731,17,42)
METHODS=('UNet-R34','DeepLabV3-R50')
DATA=compare.DATA

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):
            h.update(block)
    return h.hexdigest()

def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def state_hash(net):
    h=hashlib.sha256()
    for key,value in net.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

def binmask(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('L'))>0

def soft(x):
    return cv2.resize(x.astype('float32'),(320,320),interpolation=cv2.INTER_AREA)

def schedule(seed,n,steps):
    rng=np.random.default_rng(seed)
    which=rng.integers(n,size=(steps,4),dtype=np.int64)
    photo=rng.uniform(.85,1.15,size=(steps,4,3,1,1)).astype('float32')
    schedule_sha=hashlib.sha256(which.tobytes()+photo.tobytes()).hexdigest()
    return torch.from_numpy(which).cuda(),torch.from_numpy(photo).cuda(),schedule_sha

def train(device,method,sp,k,seed,source,split,idx,rgbcache,outdir,statepath,bind,grid_targets=None):
    ids=split['train'];dev=split['test']
    started=time.monotonic()
    outdir.mkdir(parents=True,exist_ok=True)
    steps=max(300,16*math.ceil(len(ids)/4))
    torch.manual_seed(seed);torch.cuda.manual_seed(seed)
    if method=='UNet-R34':
        net=compare.UNet();enc=net.encoder
    else:
        net=deeplabv3_resnet50(weights=None,weights_backbone=ResNet50_Weights.IMAGENET1K_V1,num_classes=1)
        enc=net.backbone
    initial=state_hash(net)
    net=net.cuda().to(memory_format=torch.channels_last)
    enc_params=list(enc.parameters())
    eid={id(p) for p in enc_params}
    opt=torch.optim.AdamW([{'params':enc_params,'lr':.0001},
                           {'params':[p for p in net.parameters() if id(p) not in eid],'lr':.001}],weight_decay=.01)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=1e-5)
    it,photo,seqsha=schedule(seed,len(ids),steps)
    if not rgbcache:
        for i in set(ids+dev):
            rgbcache[i]=compare.cm_input(idx[i])
    for i in ids+dev:
        if i not in rgbcache:rgbcache[i]=compare.cm_input(idx[i])
    inputs=torch.stack([rgbcache[i] for i in ids])
    ys=[];labelsha=hashlib.sha256()
    for i in ids:
        row=idx[i]
        valid=binmask(DATA/row['valid'])
        if grid_targets is None:
            path=DATA/row['mask'] if source=='human' else OUT/'自动标注'/sp/f'K{k}'/(i+'.png')
            h=sha(path)
            if source=='human':assert h==row['mask_sha256']
            label=binmask(path)
            assert label.shape==valid.shape
            target=soft(label&valid)
        else:
            path=grid_targets[i]
            h=sha(path)
            target=np.load(path,allow_pickle=False)
            assert target.dtype==np.float32 and target.shape==(320,320)
        labelsha.update((i+h).encode())
        ys.append(np.stack([target,soft(valid)]))
    targets=torch.from_numpy(np.stack(ys)).cuda()
    state=dict(gpu=device,pid=os.getpid(),model=method,species=sp,K=k,seed=seed,labels=source,steps=steps)
    for step in range(steps):
        x,y=inputs[it[step]],targets[it[step]]
        if step%2:x=x.flip([-1]);y=y.flip([-1])
        x=x*photo[step]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=net(x.contiguous(memory_format=torch.channels_last))
            logits=(z if isinstance(z,torch.Tensor) else z['out'])[:,0].float()
            gt,v=y.unbind(1);prob=logits.sigmoid();bw=(.55+.45*gt)*v
            loss=(F.binary_cross_entropy_with_logits(logits,gt,reduction='none')*bw).sum()/bw.sum().clamp_min(1)
            loss=loss+.35*(1-(2*(prob*gt*v).sum()+1)/((prob*v).sum()+(gt*v).sum()+1))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();lr.step()
        if step%150==0:write(statepath,dict(state,status='training',update=step))
    assert torch.isfinite(loss).item()
    net.eval()
    ck=outdir/'model.pt'
    tmp=outdir/'model.tmp'
    torch.save(net.state_dict(),tmp)
    tmp.replace(ck)
    results=[]
    with torch.inference_mode():
        for i in dev:
            row=idx[i]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(rgbcache[i][None].contiguous(memory_format=torch.channels_last))
                p=(z if isinstance(z,torch.Tensor) else z['out'])[0,0].float().sigmoid().cpu().numpy()
            pred,v=compare.output(p,row)
            path=outdir/(i+'.png')
            Image.fromarray(pred.astype('uint8')*255).save(path,compress_level=2)
            gt=binmask(DATA/row['mask'])&v
            tp=int((pred&gt).sum());fp=int(pred.sum())-tp;fn=int(gt.sum())-tp
            results.append(dict(id=i,tp=tp,fp=fp,fn=fn,tn=int(v.sum())-tp-fp-fn,png_sha256=sha(path)))
    info=dict(state,split_sha256=bind,initial_sha256=initial,aug_sha256=seqsha,label_pool_sha256=labelsha.hexdigest(),
              checkpoint_sha256=sha(ck),train=ids,support=split['support'],test=dev,counts=results,
              elapsed_s=round(time.monotonic()-started,3))
    write(outdir/'result.json',info)
    print(method,sp,k,seed,source,steps,info['elapsed_s'],flush=True)

def run(device):
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.cuda.set_device(device)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    splitfile=OUT/'划分/split.json';split=json.loads(splitfile.read_bytes());bind=sha(splitfile)
    with (DATA/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:idx={r['id']:r for r in csv.DictReader(f)}
    statepath=HERE/f'GPU{device}.json'
    todo_species=[sp for j,sp in enumerate(split) if j%2==device]
    for seed in SEEDS:
        while True:
            missing=0;ran=0
            for sp in todo_species:
                rgbcache={}
                for k in (4,8,16):
                    part=split[sp][str(k)]
                    auto_ready=all((OUT/'自动标注'/sp/f'K{k}'/(i+'.png')).is_file() for i in part['train'])
                    for method in METHODS:
                        for source in ('human','glf'):
                            path=HERE/'模型'/str(seed)/method/sp/f'K{k}'/source
                            if (path/'result.json').exists():continue
                            if source=='glf' and not auto_ready:
                                missing+=1;continue
                            ran+=1
                            train(device,method,sp,k,seed,source,part,idx,rgbcache,path,statepath,bind)
                del rgbcache
            if not missing:break
            if not ran:
                write(statepath,dict(status='waiting_for_labels',missing=missing,seed=seed))
                time.sleep(8)
    write(statepath,dict(status='complete',gpu=device,seeds=SEEDS))

if __name__=='__main__':run(int(sys.argv[1]))
