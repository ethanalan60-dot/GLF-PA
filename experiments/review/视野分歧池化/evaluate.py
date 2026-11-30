from pathlib import Path
import sys,os,ast,csv,json
W=Path(__file__).resolve().parent; OLD=W.parent/'视野与阈值调参'; FIRST=W.parent/'引导滤波与分歧融合'
worker=int(sys.argv[1]);os.environ['CUDA_VISIBLE_DEVICES']=str(worker)
ARCH=W.parents[1]/'teacher'
sys.path.insert(0,str(ARCH))
from protocol import read,write,sha,PLAN,ENGINE,DATA,data_index
from run import import_source
import torch
import torch.nn.functional as F
import cv2,numpy as np
from PIL import Image
cv2.setNumThreads(1);torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
cfg=read(OLD/'design.json');design=read(FIRST/'design.json')
for dep,names in [(OLD/'evaluate.py',['mask','counts','direct_maps']),(FIRST/'evaluate.py',['Guide','box'])]:
    nodes=[n for n in ast.parse(dep.read_text('utf-8-sig')).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(nodes,type_ignores=[]),str(dep),'exec'))
idx=data_index();plan=read(PLAN);assert sha(ENGINE)==plan['source_sha256'][ENGINE.relative_to(ARCH.parents[1]).as_posix()]
engine=import_source('paired_decoder',ENGINE)
with (W/'inherited.csv').open(encoding='utf-8-sig') as f: choices=list(csv.DictReader(f))
def points(k,fam):
    return sorted({(int(a['wi'])//100,int(a['ti']),int(a['wi'])%100) for a in choices if int(a['K'])==k and a['family']==fam})
def logodds(x):
    v=x.clamp(.000001,.999999);return (v.log()-torch.log1p(-v)).clamp(-6,6)
def pool_direct(logits,windows,h,w,weight):
    shp=(h//4,w//4)
    mean,odds,second,den=[torch.zeros(shp,device='cuda') for _ in range(4)]
    for n,(y0,y1,x0,x1) in enumerate(windows):
        y0,y1,x0,x1=y0//4,y1//4,x0//4,x1//4
        a=F.interpolate(logits[n:n+1].sigmoid(),(y1-y0,x1-x0),mode='bilinear',align_corners=False)[0,0]
        def taper(m):return (1-(2*torch.linspace(0,1,m,device='cuda')-1).abs()).clamp(.15,.75)/.75
        c=weight if n==0 else taper(y1-y0)[:,None]*taper(x1-x0)[None,:]
        sl=np.s_[y0:y1,x0:x1]
        for canvas,val in ((mean,a),(odds,logodds(a)),(second,a*a)):canvas[sl]+=c*val
        den[sl]+=c
    mu=mean/den;sd=(second/den-mu*mu).clamp_min(0).sqrt()
    return [cv2.resize(t.cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR) for t in (mu,(odds/den).sigmoid(),(mu+.35*sd).clamp(0,1))]
def pool_glf(whole,local,a):
    mean=a*whole+(1-a)*local
    def ell(v):
        c=np.clip(v,.000001,.999999)
        return np.clip(np.log(c)-np.log1p(-c),-6,6)
    odds=a*ell(whole)+(1-a)*ell(local)
    sd=np.sqrt(a*(1-a))*np.abs(whole-local)
    return [mean,1/(1+np.exp(-odds)),np.clip(mean+.35*sd,0,1).astype(np.float32)]
jobs=[j for j in plan['jobs'] if j['primary']]
for sp in list(dict.fromkeys(j['species'] for j in jobs))[worker::2]:
    images={}
    for job in [j for j in jobs if j['species']==sp]:
        k=job['K']
        for i in job['dev']:
            if i not in images:
                b=torch.load(ARCH/'冻结图像特征'/(i+'.pt'),map_location='cpu',weights_only=False)
                y=mask(DATA/idx[i]['mask']);v=mask(DATA/idx[i]['valid'])
                images[i]=(b,y,v,cv2.countNonZero(y&v),Guide(DATA/idx[i]['image'],v))
        for seed in cfg['seeds']:
            dest=W/'counts'/sp/str(k)/(str(seed)+'.json')
            if dest.exists():continue
            hist=W.parent/'heads'/sp/str(k)/str(seed)
            ref={r['id']:r for r in read(FIRST/'counts'/sp/str(k)/(str(seed)+'.json'))}
            headpath=(ARCH/'模型与预测'/sp/f'K{k}'/job['arm'] if seed==731 else hist)/'head.pt'
            head,mean,std,_,info=engine.load_checkpoint(headpath)
            assert info['training_ids']==job['training'] and info['seed']==seed
            rows=[]
            for i in job['dev']:
                b,y,v,npos,guide=images[i];logits=[]
                hook=head.register_forward_hook(lambda layer,args,out:logits.append(out.detach().float()))
                try:z=engine.predict(b,head,mean,std,job['config'])
                finally:hook.remove()
                whole,local=[z[x].astype('float16').astype('float32') for x in ('whole','crops')]
                row={'id':i,'glf':{},'aligned':{}}
                for fam in ('glf','aligned'):
                    requested=points(k,fam)
                    for wi in sorted({w for w,t,r in requested}):
                        weight=cfg['methods'][fam][wi]
                        preds=pool_glf(whole,local,weight) if fam=='glf' else pool_direct(logits[0],b['windows'],*v.shape,weight)
                        for rad in sorted({r for w,t,r in requested if w==wi}):
                            for pidx,p in enumerate(preds):
                                prob=guide.refine(p,rad) if rad else p
                                for w,ti,r in requested:
                                    if w!=wi or r!=rad:continue
                                    result=counts(prob,cfg['thresholds'][ti],v,y,npos)
                                    if pidx==0:assert result==ref[i][fam][f'{wi}_{ti}_{rad}']
                                    row[fam][f'{wi*100+rad}_{ti}_{pidx}']=result
                rows.append(row)
            write(dest,rows);print(sp,k,seed,flush=True)
