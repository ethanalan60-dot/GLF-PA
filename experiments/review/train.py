from pathlib import Path
import sys,os,json,hashlib
W=Path(__file__).resolve().parent;G=W.parent;ten=G;old=ten/'teacher'
shard=int(sys.argv[1]);os.environ['CUDA_VISIBLE_DEVICES']=str(shard)
sys.path.insert(0,str(old))
from run import import_source,training_record,native_mask
from protocol import PLAN,ENGINE,read,data_index,DATA,sha,write
import torch,cv2,numpy as np
import torch.nn.functional as F
from PIL import Image
torch.set_num_threads(2);cv2.setNumThreads(1)
def students():
 sys.path.insert(0,str(ten/'students/training'));import paired
 part=read(ten/'students/划分/split.json')['狐尾藻']['16']
 idx=data_index();cache={}
 torch.cuda.set_device(0);torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 for sd in (103,211):
  for label in ('human','glf'):
   dest=W/'students'/str(sd)/label
   if not (dest/'model.pt').exists():paired.train(0,'UNet-R34','狐尾藻',16,sd,label,part,idx,cache,dest,W/'student_state.json',sha(W/'protocol.json'))
if shard==1:students()
engine=import_source('review_decoder',ENGINE);plan=read(PLAN);assert sha(ENGINE)==plan['source_sha256'][ENGINE.relative_to(old.parents[1]).as_posix()]
idx=data_index()
def mask(p):
 with Image.open(p) as im:return np.asarray(im.convert('L'))>0
def count(p,y,v):
 return [int((p&y&v).sum()),int((p&~y&v).sum()),int((~p&y&v).sum())]
jobs=[j for j in plan['jobs'] if j['primary']]
for sp in list(dict.fromkeys(j['species'] for j in jobs))[shard::2]:
 bundles={}; rec={}
 for j in [i for i in jobs if i['species']==sp]:
  k=j['K']
  for i in j['training']+j['dev']:
   if i not in bundles:bundles[i]=torch.load(old/'冻结图像特征'/(i+'.pt'),map_location='cpu',weights_only=False)
  for i in j['training']:
   if i not in rec:rec[i]=training_record(idx[i])
  for sd in (731,17,42,103,211):
   dest=W/'heads'/sp/str(k)/str(sd);dest.mkdir(exist_ok=True,parents=True)
   cfg=j['config'];saved=(old/'模型与预测'/sp/f'K{k}'/j['arm'] if sd==731 else dest)/'head.pt'
   if (dest/'counts.json').exists() and saved.exists():continue
   if saved.exists():head,mean,std,_,info=engine.load_checkpoint(saved)
   else:head,mean,std,info=engine.fit([bundles[i] for i in j['training']],[rec[i] for i in j['training']],sd,cfg,dest)
   assert info['seed']==sd and info['steps']==800 and info['training_ids']==j['training']
   torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
   rows=[]
   for i in j['dev']:
    b=bundles[i];logits=[]
    hook=head.register_forward_hook(lambda mod,args,out:logits.append(out.detach().float()))
    try:z=engine.predict(b,head,mean,std,cfg)
    finally:hook.remove()
    whole,crop=[z[x].astype('float16').astype('float32') for x in ('whole','crops')]
    y=mask(DATA/idx[i]['mask']);v=mask(DATA/idx[i]['valid']);rows0={}
    for key,alpha in [('whole',1.),('glf',.5)]:
     p=native_mask(whole,crop,{'alpha':alpha,'threshold':.5},v,256)
     if sd==731 and key=='glf': assert np.array_equal(p,mask(old/'模型与预测'/sp/f'K{k}'/j['arm']/'fixed'/(i+'.png')))
     rows0[key]=count(p,y,v)
    # Direct decoder uses a quarter-resolution canvas, triangular taper and fixed whole-view weight.
    h,w=v.shape;acc=torch.zeros((h//4,w//4),device='cuda');wt=torch.zeros_like(acc)
    for n,(y0,y1,x0,x1) in enumerate(b['windows']):
     ya,yb,xa,xb=y0//4,y1//4,x0//4,x1//4
     a=F.interpolate(logits[0][n:n+1].sigmoid(),(yb-ya,xb-xa),mode='bilinear',align_corners=False)[0,0]
     taper=lambda m:(1-(2*torch.linspace(0,1,m,device='cuda')-1).abs()).clamp(.15,.75)/.75
     wgt=.72 if n==0 else taper(yb-ya)[:,None]*taper(xb-xa)[None,:]
     acc[ya:yb,xa:xb]+=wgt*a;wt[ya:yb,xa:xb]+=wgt
    prob=cv2.resize((acc/wt).cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR)
    rows0['aligned']=count(native_mask(prob,prob,{'alpha':1.,'threshold':.5},v,256),y,v)
    rows.append(dict(id=i,**rows0))
   write(dest/'counts.json',rows)
   print(sp,k,sd,flush=True)
