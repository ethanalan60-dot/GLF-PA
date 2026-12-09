"""Run one frozen K16 fourteen-view decoder over the complete Solanum acquisition."""
from contextlib import ExitStack
from pathlib import Path
import cv2,numpy as np,pandas as pd,rasterio as rio,torch
from rasterio.windows import Window
from PIL import Image
import sys,time,json,math,os
from map114 import HOME,PROJECT,APP,DATA,SRC,OUT,save,sha,Predictor
sys.path.insert(0,str(PROJECT/'十物种自主研发_20261201/round1'))
from historical import Historical
sys.path.insert(0,str(HOME.parent/'02_methods'))
from unified_fine import scores,features_for_heads,edge_share
from boundary_transfer import load_upsampler
from shared_readout import shared_scores
DEST=OUT/'unified14_shared';DEST.mkdir(exist_ok=True)
ARMS=['aligned','near_aligned','equal14','fine','fine_direct_anyup','fine_boundary','scale_only','coarse_only','boundary_only','combined','shared_anchor','shared_near','shared_scale','shared_near_scale','shared_edge_scale','shared_combined']
def y_mask(p):return np.asarray(Image.open(p).convert('L'))>0
def image_tile(src,y,x):
 height,width=src.shape;h=min(768,height-y);w=min(768,width-x);win=Window(x,y,w,h)
 a=max(y-128,0);b=max(x-128,0);A=min(y+896,height);B=min(x+896,width);oy=a-y+128;ox=b-x+128
 rgba=np.zeros((4,1024,1024),np.uint8);rgba[:,oy:oy+A-a,ox:ox+B-b]=src.read(window=Window(b,a,B-b,A-a));v=rgba[3]>0
 rgb=np.moveaxis(rgba[:3],0,2).copy();rgb[~v]=0
 return win,np.s_[128:128+h,128:128+w],rgb,v
@torch.inference_mode()
def run():
 enc=Predictor(APP/'models','cuda');r=Historical();job=next(j for j in r.plan['jobs'] if j['primary'] and j['species']=='刺萼龙葵' and j['K']==16)
 model,ck=r.head(job,731);assert sha(ck)==json.loads((OUT/'inference_complete.json').read_text('utf8'))['head']['original_sha256']
 f=edge_share([(y_mask(DATA/r.idx[i]['mask']),y_mask(DATA/r.idx[i]['valid'])) for i in job['training']])
 net=load_upsampler();source=sha(SRC);assert source==json.loads((OUT/'inference_complete.json').read_text('utf8'))['input_sha256'];foot=json.loads((OUT/'protocol.json').read_text('utf8'));assert set(job['training'])==set(foot['support'])
 plan=dict(source=source,support=job['training'],shape_share=f,head_sha=sha(ck),model_seed=731,views=[1,4,9],decision=.5,components='native outputs, no component removal for any compared method',arms=ARMS,version=sha(HOME.parent/'02_methods/unified_fine.py'),shared_version=sha(HOME.parent/'02_methods/shared_readout.py'),readout='Local 1024 × 1024 footprints. Original central 768 × 768 valid-core ownership and alpha.9 local windows 384 × 384 at offsets 0,320,640. Only 10 independently annotated tile footprints of the full acquisition have a review reference.',method_scope='A comparison on one real development acquisition with no K16 source tile from the acquisition.')
 fp=DEST/'protocol.json'
 if fp.is_file():assert json.loads(fp.read_text('utf8'))==plan
 else:save(fp,plan)
 start=time.time();tiles=DEST/'tiles';tiles.mkdir(exist_ok=True)
 with rio.open(SRC) as src:
  n=math.ceil(src.width/768)*math.ceil(src.height/768);seq=0;ws=[(y,y+384,x,x+384) for y in [0,320,640] for x in [0,320,640]]
  for y in range(0,src.height,768):
   for x in range(0,src.width,768):
    seq+=1;pack=tiles/f'r{y:05d}_c{x:05d}.npz'
    if pack.is_file():continue
    win,sl,rgb,v=image_tile(src,y,x);vc=v[sl];h,w=vc.shape
    if vc.any():
     bc=enc.features(rgb,lambda *args:None)
     zi=torch.stack([enc.encoder.features(enc.backbone,rgb[b:B,a:A]).cpu().half() for b,B,a,A in ws]);bf=dict(bc,features=torch.cat([bc['features'][:1],zi]),windows=[bc['windows'][0],*ws]);torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
     hi=features_for_heads(net,rgb,bf,{0:model})[0];q=scores(r,bc,bf,model,hi,v,f)
     q.update(shared_scores(bc,bf,r.logits(bc,model),r.logits(bf,model),rgb,v,16,f,q['fine'],q['fine_boundary']))
     masks=np.stack([((q[name][sl]>=.5)&vc) for name in ARMS])
    else:masks=np.zeros((len(ARMS),h,w),bool)
    tmp=pack.with_suffix('.tmp'); 
    with tmp.open('wb') as stream:np.savez_compressed(stream,valid=np.packbits(vc),masks=np.packbits(masks.reshape(len(ARMS),-1),axis=1),shape=np.array([h,w],np.int32))
    tmp.replace(pack)
    if seq%10==0:save(DEST/'progress.json',dict(tiles=seq,total=n,seconds=time.time()-start));print(seq,n,round(time.time()-start),flush=True)
 with ExitStack() as stack:
  src=stack.enter_context(rio.open(SRC));ref=stack.enter_context(rio.open(OUT/'reference_observed_only.tif'))
  proto=ref.profile;dss=[stack.enter_context(rio.open(DEST/(a+'.partial.tif'),'w',**proto)) for a in ARMS];tot=np.zeros((len(ARMS),2),np.int64);regions=[]
  for y in range(0,src.height,768):
   for x in range(0,src.width,768):
    with np.load(tiles/f'r{y:05d}_c{x:05d}.npz') as z:
     h,w=z['shape'];vc=np.unpackbits(z['valid'],count=h*w).reshape(h,w).astype(bool);layer=np.unpackbits(z['masks'],axis=1,count=h*w).reshape(len(ARMS),h,w)
    win=Window(x,y,w,h);assert np.array_equal(vc,src.read(4,window=win)>0)
    for k,ds in enumerate(dss):
     m=layer[k];ds.write(np.where(vc,m,255).astype('uint8'),1,window=win);tot[k]+=[int(vc.sum()),int(m.sum())]
    for yy in range(0,h,256):
     for xx in range(0,w,256):
      s=np.s_[yy:yy+256,xx:xx+256];nv=int(vc[s].sum())
      if nv:regions.append([y+yy,x+xx,nv]+[int(m[s].sum()) for m in layer])
  crs=src.crs.to_string();pix=abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)
 for a in ARMS:(DEST/(a+'.partial.tif')).replace(DEST/(a+'.tif'))
 pd.DataFrame(regions,columns=['y','x','valid',*ARMS]).to_csv(DEST/'grid256.csv.gz',index=False)
 pd.DataFrame([(a,int(n),int(m),n*pix,m*pix,100*m/n) for a,(n,m) in zip(ARMS,tot)],columns=['method','valid_pixels','target_pixels','valid_m2','predicted_m2','cover_pct']).to_csv(DEST/'whole_scene.csv',index=False)
 counts=[]
 with rio.open(OUT/'reference_observed_only.tif') as ref:
  for a in ARMS:
   with rio.open(DEST/(a+'.tif')) as ds:
    assert ds.transform==ref.transform and ds.crs==ref.crs and ds.shape==ref.shape
    for i in job['dev']:
     import re
     y,x=map(int,re.search(r'_r(\d+)_c(\d+)',i).groups());w=Window(x,y,1024,1024);raw=ref.read(1,window=w);m=ds.read(1,window=w);v=raw!=255;t=raw==1;p=m==1;assert np.array_equal(v,m!=255)
     counts.append([a,i,v.sum(),t.sum(),p.sum(),(t&p).sum(),((~t)&p).sum(),(t&~p).sum()])
 df=pd.DataFrame(counts,columns=['method','id','valid','truth','pred','tp','fp','fn']);df['cover_error_pp']=100*(df.pred-df.truth)/df.valid;df['area_error_m2']=(df.pred-df.truth)*pix;df.to_csv(DEST/'reference_tiles.csv',index=False);g=df.groupby('method')[['truth','pred','tp','fp','fn']].sum();g['IoU_pct']=100*g.tp/(g.tp+g.fp+g.fn);g['mean_absolute_tile_error_m2']=df.groupby('method').area_error_m2.apply(lambda x:x.abs().mean());g.to_csv(DEST/'reference_summary.csv')
 save(DEST/'completion.json',dict(source=source,source_crs=crs,grid_tiles=n,valid_area_m2=tot[0,0]*pix,native_pixel_m2=pix,outputs={a:sha(DEST/(a+'.tif')) for a in ARMS},seconds=time.time()-start))
if __name__=='__main__':run()
