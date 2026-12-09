"""Map one Aug 2025 Solanum orthomosaic using the same K16 head and two readouts.
Run with the research Python environment. Default input is the full original GeoTIFF.
Each overlapping model footprint contributes its central 768-pixel core just once.
"""
import os
import os,sys,json,time,math,csv,hashlib
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import rasterio as rio
from rasterio.windows import Window
from rasterio.transform import array_bounds
from PIL import Image
import torch,cv2,pandas as pd
import torch.nn.functional as F

HOME=Path(__file__).resolve().parent
PROJECT=HOME.parents[1]
APP=PROJECT/'开源发布_20261130/GLF-PA'
DATA=PROJECT/'dataset'
SRC=PROJECT/'114.tif'
OUT=HOME/'orthomosaic114'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(APP/'app'))
from glf_worker import Predictor
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
 return h.hexdigest()
def save(p,obj):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)
def joint(model,b,head,valid):
 capture=[]
 hook=head[0].register_forward_hook(lambda m,i,o:capture.append(o.detach().float()))
 torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
 torch.backends.cudnn.benchmark=True
 try:pred=model.decoder.predict(b,*head)
 finally:hook.remove()
 g,l=[pred[k].astype(np.float16).astype(np.float32) for k in ('whole','crops')]
 # Exact reference projector in experiments/review/train.py.
 acc=torch.zeros((256,256),device=head[1].device if head[1].is_cuda else 'cuda')
 wt=torch.zeros_like(acc)
 for n,(y0,y1,x0,x1) in enumerate(b['windows']):
  ya,yb,xa,xb=y0//4,y1//4,x0//4,x1//4
  view=F.interpolate(capture[0][n:n+1].sigmoid(),(yb-ya,xb-xa),mode='bilinear',align_corners=False)[0,0]
  def taper(m):return (1-(2*torch.linspace(0,1,m,device=acc.device)-1).abs()).clamp(.15,.75)/.75
  weight=.72 if not n else taper(yb-ya)[:,None]*taper(xb-xa)[None,:]
  acc[ya:yb,xa:xb]+=view*weight;wt[ya:yb,xa:xb]+=weight
 baseline=cv2.resize((acc/wt).cpu().numpy(),(1024,1024),interpolation=cv2.INTER_LINEAR)
 p=(g+l)*.5
 return model.native_mask(g,l,model.catalog,valid,256),model.native_mask(baseline,baseline,model.catalog,valid,256),p

def main():
 start=time.time()
 dev=json.loads((Path(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'manifests/fixed/fixed_dev116.json'))).read_text('utf8'))['by_species']['刺萼龙葵']
 sup=json.loads((Path(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'manifests/fixed/original_k16_support.json'))).read_text('utf8'))['by_species']['刺萼龙葵']
 assert len(sup)==16 and len(dev)==10 and all('_114_114_' in x for x in dev) and all('_114_114_' not in x for x in sup)
 runtime=dict(device=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),support=sup,evaluation=dev,scene='114',selection='Only dedicated domestic Solanum development orthomosaic. Selected by existing evaluation membership and original georeferencing, before inspecting any whole-scene output.',source=str(SRC),stride=768,halo=128,input_size=1024,stitch='Retain central core in overlapping footprints. Right/bottom partial cores cropped to actual extent.',filter='Native connected component filter of 256 pixels per model footprint, before core cropping.',budget=16)
 save(OUT/'protocol.json',runtime)
 model=Predictor(APP/'models','cuda');head,info=model.head('刺萼龙葵',16)
 rows=[]
 with ExitStack() as stack:
  src=stack.enter_context(rio.open(SRC))
  assert src.crs.is_projected and src.crs.linear_units in ['metre','meter'] and src.count==4
  crs=src.crs.to_string();tr=src.transform
  meta=dict(driver='GTiff',width=src.width,height=src.height,count=1,dtype='uint8',nodata=255,crs=src.crs,transform=tr,compress='deflate',tiled=True,blockxsize=256,blockysize=256,BIGTIFF='IF_SAFER')
  masks=[stack.enter_context(rio.open(OUT/(k+'.partial.tif'),'w',**meta)) for k in ['GLF_PA_K16','DINOv3_matched_K16']]
  # Read every footprint, including edge tiles with <95% valid coverage. Review eligibility is applied separately.
  n=math.ceil(src.width/768)*math.ceil(src.height/768);i=0
  for y in range(0,src.height,768):
   for x in range(0,src.width,768):
    w=min(768,src.width-x);h=min(768,src.height-y);win=Window(x,y,w,h)
    yy,xx=max(y-128,0),max(x-128,0);y2=min(y+896,src.height);x2=min(x+896,src.width)
    rgba=np.zeros((4,1024,1024),dtype='uint8')
    oy=yy-y+128;ox=xx-x+128
    rgba[:,oy:oy+y2-yy,ox:ox+x2-xx]=src.read(window=Window(xx,yy,x2-xx,y2-yy))
    valid=rgba[3]>0;crop=np.s_[128:128+h,128:128+w];vc=valid[crop]
    if vc.any():
     rgb=np.moveaxis(rgba[:3],0,2).copy();rgb[~valid]=0
     g,b,p=joint(model,model.features(rgb,lambda *args:None),head,valid)
     for layer,ds in zip([g,b],masks):ds.write(np.where(vc,layer[crop],255).astype('uint8'),1,window=win)
     pp=np.clip(p[crop].astype(np.float64),1e-10,1-1e-10);ent=-pp*np.log2(pp)-(1-pp)*np.log2(1-pp)
     for dy in range(0,h,256):
      for dx in range(0,w,256):
       sl=np.s_[dy:dy+256,dx:dx+256];u=vc[sl];nn=int(u.sum())
       if nn:rows.append([x+dx,y+dy,u.shape[1],u.shape[0],nn,int(g[crop][sl][u].sum()),int(b[crop][sl][u].sum()),float(ent[sl][u].mean())])
    else:
     for ds in masks:ds.write(np.full((h,w),255,dtype='uint8'),1,window=win)
    i+=1
    if i%20==0:save(OUT/'progress.json',dict(tiles=i,total=n,elapsed_seconds=time.time()-start))
 for name in ['GLF_PA_K16','DINOv3_matched_K16']:(OUT/(name+'.partial.tif')).replace(OUT/(name+'.tif'))
 pd.DataFrame(rows,columns=['x','y','width','height','valid_pixels','glf_pixels','dino_pixels','entropy_bits']).to_csv(OUT/'region_scores.csv.gz',index=False)
 save(OUT/'inference_complete.json',dict(input_sha256=sha(SRC),head=info,tiles=n,crs=crs,transform=list(tr),elapsed_seconds=time.time()-start,files={n:sha(OUT/n) for n in ['GLF_PA_K16.tif','DINOv3_matched_K16.tif','region_scores.csv.gz']}))
 save(OUT/'progress.json',dict(tiles=n,total=n,status='complete',elapsed_seconds=time.time()-start))
if __name__=='__main__':main()

