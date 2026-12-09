"""Replay each archived support-specific head once. Candidate scoring requires no query masks."""
import os
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import hashlib,json,time,sys
import cv2,numpy as np,pandas as pd,torch
import torch.nn.functional as F
from PIL import Image
out=Path(__file__).resolve().parent
root=out.parents[2]
repo=root/'开源发布_20261130/GLF-PA'
acq=root/'十物种自主研发_20261201/acquisition'
multi=acq/'multiseed'
sys.path[:0]=[str(repo/'models'),str(acq)]
import decoder_engine as decoder
from native_mask import native_mask
from freeze_rosters import feature_path
def load(file):return json.loads(Path(file).read_text('utf-8-sig'))
def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def plane(p):return np.array(Image.open(p).convert('L'))>0
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),'utf8');t.replace(p)
def aligned(logits,windows,h,w):
 device=logits.device
 acc=torch.zeros((h//4,w//4),device=device);wt=torch.zeros_like(acc)
 for n,(y0,y1,x0,x1) in enumerate(windows):
  a,b,c,d=y0//4,y1//4,x0//4,x1//4
  view=F.interpolate(logits[n:n+1].sigmoid(),(b-a,d-c),mode='bilinear',align_corners=False)[0,0]
  def taper(k):return (1-(2*torch.linspace(0,1,k,device=device)-1).abs()).clamp(.15,.75)/.75
  weight=.72 if n==0 else taper(b-a)[:,None]*taper(d-c)[None,:]
  acc[a:b,c:d]+=view*weight;wt[a:b,c:d]+=weight
 return cv2.resize((acc/wt).cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR)
def descriptors(prob,other,mask,valid,area,i):
 rows=[]
 for y in range(0,valid.shape[0],256):
  for x in range(0,valid.shape[1],256):
   sl=np.s_[y:y+256,x:x+256];v=valid[sl];n=int(v.sum())
   if n<.95*65536:continue
   p=prob[sl][v].astype(np.float64).clip(1e-10,1-1e-10);m=mask[sl][v]
   rows.append(dict(tile=i,x=x,y=y,valid=n,area=n*area,entropy=float((-p*np.log2(p)-(1-p)*np.log2(1-p)).mean()),view_difference=float(other[sl][v].mean()),signed=float((m-p).sum()*area),uncertainty=float(np.where(m,1-p,p).sum()*area)))
 return rows
def main():
 spec=load(out/'freeze.json');bindings=pd.read_csv(multi/'nominal_model_bindings.csv')
 bindings=bindings[bindings.species.isin(spec['species']) & bindings.arm.isin(spec['selection']) & (bindings.optimizer_seed==spec['optimizer_seed'])]
 contexts=load(multi/'tasks.json')['contexts']
 meta=pd.read_csv(repo/'dataset/manifest.csv').set_index('id')
 geo=pd.read_csv(Path(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'thesis/最终润色_20261125/源件/数据/空间与角色索引.csv'))).set_index('image_id')
 fixed=load(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'manifests/fixed/pilot_fixed_dev116.json'))['by_species']
 torch.set_num_threads(2);cv2.setNumThreads(1)
 torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
 rootout=out/'predictions';rootout.mkdir(exist_ok=True)
 bindings.to_csv(out/'bindings.csv',index=False)
 for sp,df in bindings.groupby('species',sort=False):
  cache={}
  for i in fixed[sp]:
   b=torch.load(feature_path(i),map_location='cpu',weights_only=False);assert b['image_sha256']==meta.loc[i,'image_sha256'];g=geo.loc[i];cache[i]=(b,plane(root/'dataset'/meta.loc[i,'valid']),abs(g.gsd_x_m*g.gsd_y_m))
  for row in df.drop_duplicates('head_key').itertuples():
   folder=rootout/row.head_key;folder.mkdir(exist_ok=True)
   if (folder/'finished.json').exists():continue
   ctx=contexts[row.context_key];ck=Path(ctx['source731'])/'head.pt'; assert digest(ck)==row.head_sha
   head,mean,std,cfg,info=decoder.load_checkpoint(ck)
   ids=info['training_ids'];assert ids==ctx['spec']['support'] and len(ids)==row.K and not set(ids)&cache.keys()
   support_area=sum(plane(root/'dataset'/meta.loc[i,'valid']).sum()*abs(geo.loc[i,'gsd_x_m']*geo.loc[i,'gsd_y_m']) for i in ids)
   start=time.perf_counter();records=[]
   for i,(b,v,area) in cache.items():
    grids=[];hook=head.register_forward_hook(lambda m,a,o:grids.append(o.detach().float()))
    try:probs=decoder.predict(b,head,mean,std,cfg)
    finally:hook.remove()
    whole,local=(probs[k].astype('float16').astype('float32') for k in ['whole','crops'])
    models={'whole':whole,'aligned':aligned(grids[0],b['windows'],*v.shape),'glf':(whole+local)*.5}
    masks={}
    for method,p in models.items():
     mask=native_mask(p,p,dict(alpha=1.,threshold=.5),v,256);masks[method]=np.packbits(mask)
     rows=descriptors(p,np.abs(whole-local),mask,v,area,i)
     for rec in rows:rec['readout']=method
     records.extend(rows)
    np.savez_compressed(folder/(i+'.npz'),**masks,logits=grids[0].cpu().numpy())
   pd.DataFrame(records).to_csv(folder/'region_scores.csv.gz',index=False)
   write(folder/'finished.json',dict(species=sp,K=int(row.K),support=ids,support_area_m2=support_area,weight=str(ck),sha256=row.head_sha,elapsed_seconds=time.perf_counter()-start,query_tiles=list(cache),device=torch.cuda.get_device_name(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),source_sha256=digest(__file__)))
   print('finished',sp,row.K,row.arm,row.salt,flush=True)
 write(out/'prediction_complete.json',{'nominal':len(bindings),'unique':int(bindings.head_key.nunique())})
if __name__=='__main__':main()

