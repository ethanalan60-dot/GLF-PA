from pathlib import Path
import json, sys, os
W = Path(__file__).resolve().parent
ROOT = W.parents[1]
ARCH = ROOT / 'teacher'
sys.path.insert(0, str(ARCH))
worker = int(sys.argv[1])
os.environ['CUDA_VISIBLE_DEVICES'] = str(worker)
from protocol import read, write, sha, PLAN, ENGINE, DATA, data_index
from run import import_source
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

cv2.setNumThreads(1)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
plan = read(PLAN)
assert sha(ENGINE) == plan['source_sha256'][ENGINE.relative_to(ARCH.parents[1]).as_posix()]
cfg = read(W / 'design.json')
engine = import_source('review_decoder', ENGINE)
idx = data_index()

def mask(path):
    with Image.open(path) as image:
        return (np.asarray(image.convert('L')) > 0).astype(np.uint8)

def counts(prob, threshold, valid, target, npos):
    binary = (prob >= threshold).astype(np.uint8) & valid
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    keep = (stats[:, cv2.CC_STAT_AREA] >= cfg['minimum_area']).astype(np.uint8)
    keep[0] = 0
    pred = keep[labels]
    tp = cv2.countNonZero(pred & target)
    return [tp, cv2.countNonZero(pred) - tp, npos - tp]

def direct_maps(logits, windows, h, w):
    shape = (h//4, w//4)
    numerators = [torch.zeros(shape, device='cuda') for _ in cfg['methods']['aligned']]
    denominators = [torch.zeros_like(x) for x in numerators]
    for n,(y0,y1,x0,x1) in enumerate(windows):
        ya,yb,xa,xb = y0//4,y1//4,x0//4,x1//4
        out = F.interpolate(logits[n:n+1].sigmoid(), (yb-ya,xb-xa), mode='bilinear',align_corners=False)[0,0]
        def taper(m):
            return (1-(2*torch.linspace(0,1,m,device='cuda')-1).abs()).clamp(.15,.75)/.75
        if n:
            local = taper(yb-ya)[:,None] * taper(xb-xa)[None,:]
        for weight,acc,wt in zip(cfg['methods']['aligned'], numerators, denominators):
            coef = local if n else weight
            acc[ya:yb,xa:xb] += coef*out
            wt[ya:yb,xa:xb] += coef
    return [cv2.resize((a/wt).cpu().numpy(), (w,h), interpolation=cv2.INTER_LINEAR) for a,wt in zip(numerators, denominators)]

jobs = [j for j in plan['jobs'] if j['primary']]
for sp in list(dict.fromkeys(j['species'] for j in jobs))[worker::2]:
    images = {}
    for job in [j for j in jobs if j['species'] == sp]:
        k = job['K']
        for i in job['dev']:
            if i not in images:
                b = torch.load(ARCH/'冻结图像特征'/(i+'.pt'), map_location='cpu', weights_only=False)
                y = mask(DATA/idx[i]['mask'])
                v = mask(DATA/idx[i]['valid'])
                images[i] = (b,y,v,cv2.countNonZero(y&v))
        for seed in cfg['seeds']:
            dest = W/'counts'/sp/str(k)/(str(seed)+'.json')
            if dest.exists():
                continue
            hist = W.parent/'heads'/sp/str(k)/str(seed)
            reference = {r['id']: r for r in read(hist/'counts.json')}
            headpath = (ARCH/'模型与预测'/sp/f'K{k}'/job['arm'] if seed==731 else hist)/'head.pt'
            head,mean,std,_,info = engine.load_checkpoint(headpath)
            assert info['training_ids']==job['training'] and info['seed']==seed
            rows = []
            for i in job['dev']:
                b,y,v,npos = images[i]
                logits = []
                handle = head.register_forward_hook(lambda layer,args,out: logits.append(out.detach().float()))
                try:
                    z = engine.predict(b,head,mean,std,job['config'])
                finally:
                    handle.remove()
                whole,local = [z[x].astype('float16').astype('float32') for x in ('whole','crops')]
                maps = {'glf':[a*whole+(1-a)*local for a in cfg['methods']['glf']],
                        'aligned': direct_maps(logits[0],b['windows'],*v.shape)}
                row = {'id':i}
                for name,values in maps.items():
                    row[name] = [[counts(p,t,v,y,npos) for t in cfg['thresholds']] for p in values]
                    assert row[name][0][0]==reference[i][name], (sp,k,seed,i,name,row[name][0][0],reference[i][name])
                rows.append(row)
            write(dest,rows)
            print(sp,k,seed,flush=True)
