from pathlib import Path
import ast,csv,json,os,sys
W=Path(__file__).resolve().parent
OLD=W.parent/'视野与阈值调参'
ROOT=W.parents[1]
ARCH=ROOT/'teacher'
sys.path.insert(0,str(ARCH))
worker=int(sys.argv[1]);os.environ['CUDA_VISIBLE_DEVICES']=str(worker)
from protocol import read,write,sha,PLAN,ENGINE,DATA,data_index
from run import import_source
import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
cv2.setNumThreads(1);torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.backends.cudnn.benchmark=True
cfg=read(OLD/'design.json')
design=read(W/'design.json')
# Execute only the original pure decoding/count functions, without launching the old worker.
src=ast.parse((OLD/'evaluate.py').read_text('utf-8-sig'))
functions=[n for n in src.body if isinstance(n,ast.FunctionDef) and n.name in {'mask','counts','direct_maps'}]
assert len(functions)==3
exec(compile(ast.Module(body=functions,type_ignores=[]),str(OLD/'evaluate.py'),'exec'))
idx=data_index();plan=read(PLAN);assert sha(ENGINE)==plan['source_sha256'][ENGINE.relative_to(ARCH.parents[1]).as_posix()]
engine=import_source('paired_decoder',ENGINE)
with (OLD/'chosen_on_other_nine.csv').open(encoding='utf-8-sig') as f: choices=list(csv.DictReader(f))
def selected_points(k,name):
    return sorted({(int(v['wi']),int(v['ti'])) for v in choices if int(v['K'])==k and v['family']==name})
def box(x,r):
    return cv2.boxFilter(x,-1,(2*r+1,2*r+1),normalize=True,borderType=cv2.BORDER_REFLECT_101)
class Guide:
    def __init__(self,path,valid):
        with Image.open(path) as im:
            rgb=np.asarray(im.convert('RGB'),dtype=np.float32)/255
        red,green,blue=rgb.transpose(2,0,1)
        self.x=.299*red+.587*green+.114*blue
        self.y=green-.5*(red+blue)
        self.valid=valid.astype(np.float32)
        self.cache={}
    def prepare(self,r):
        if r in self.cache:return self.cache[r]
        inv=1/np.maximum(box(self.valid,r),1e-6)
        def avg(v):return box(v*self.valid,r)*inv
        x,y=self.x,self.y;mx,my=avg(x),avg(y)
        a=np.maximum(0,avg(x*x)-mx*mx)+design['epsilon']
        b=avg(x*y)-mx*my
        d=np.maximum(0,avg(y*y)-my*my)+design['epsilon']
        det=np.maximum(a*d-b*b,1e-12)
        self.cache[r]=(inv,mx,my,d/det,-b/det,a/det)
        return self.cache[r]
    def refine(self,p,r):
        inv,mx,my,ia,ib,id_=self.prepare(r)
        def avg(v):return box(v*self.valid,r)*inv
        mp=avg(p)
        xp=avg(self.x*p)-mx*mp;yp=avg(self.y*p)-my*mp
        ax=ia*xp+ib*yp;ay=ib*xp+id_*yp
        bias=mp-ax*mx-ay*my
        return np.clip(avg(ax)*self.x+avg(ay)*self.y+avg(bias),0,1)
def points_key(wi,ti,r):return f'{wi}_{ti}_{r}'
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
            ref={r['id']:r for r in read(OLD/'counts'/sp/str(k)/(str(seed)+'.json'))}
            headpath=(ARCH/'模型与预测'/sp/f'K{k}'/job['arm'] if seed==731 else hist)/'head.pt'
            head,mean,std,_,info=engine.load_checkpoint(headpath)
            assert info['training_ids']==job['training'] and info['seed']==seed
            rows=[]
            for i in job['dev']:
                b,y,v,npos,guide=images[i]
                logits=[]
                handle=head.register_forward_hook(lambda layer,args,out:logits.append(out.detach().float()))
                try:z=engine.predict(b,head,mean,std,job['config'])
                finally:handle.remove()
                whole,local=[z[x].astype('float16').astype('float32') for x in ('whole','crops')]
                maps={'glf':[a*whole+(1-a)*local for a in cfg['methods']['glf']], 'aligned':direct_maps(logits[0],b['windows'],*v.shape)}
                row={'id':i}
                for name,values in maps.items():
                    row[name]={}
                    for wi in sorted({w for w,t in selected_points(k,name)}):
                        for r in design['candidates']:
                            p=values[wi] if r==0 else guide.refine(values[wi],r)
                            for w,ti in selected_points(k,name):
                                if w!=wi:continue
                                result=counts(p,cfg['thresholds'][ti],v,y,npos)
                                if r==0:assert result==ref[i][name][wi][ti]
                                row[name][points_key(w,ti,r)]=result
                rows.append(row)
            write(dest,rows);print(sp,k,seed,flush=True)
