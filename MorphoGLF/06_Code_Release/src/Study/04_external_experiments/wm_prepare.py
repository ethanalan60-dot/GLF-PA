"""WeedMap 004 labelled supplies, 003 imagery-only geometry and features, official test labels stay sealed."""
from wg_prepare import HERE,PROJECT,MODEL,encoder,engine,ranked
from pathlib import Path
import numpy as np,rasterio,torch,sys,json,time,cv2,io,zipfile,hashlib
from rasterio.warp import reproject,Resampling
from PIL import Image
W=HERE/'weedmap';W.mkdir(exist_ok=True)
DATA=HERE.parent/'01_datasets/weedmap'
SEEDS=[17,42,73,137,2026]
def write(name,obj):engine.atomic_json(W/name,obj)
def image_data(scene):
 src=DATA if scene=='004' else DATA/'003'
 r=rasterio.open(src/'transparent_reflectance_red.tif')
 rgb=np.asarray(Image.open(src/'RGB.png').convert('RGB'))
 v=r.dataset_mask()>0;assert rgb.shape[:2]==v.shape and r.crs.to_epsg()==32632
 return r,rgb,v
def prepare():
 started=time.time()
 a,rga,va=image_data('004');b,rgb,vb=image_data('003')
 cut=(a.bounds.left+a.bounds.right)/2
 evalmask=vb & (b.transform.c+(np.arange(b.width)+.5)*b.transform.a>=cut+5)[None,:]
 ov=np.zeros(vb.shape,np.uint8)
 reproject(va.astype(np.uint8),ov,src_transform=a.transform,src_crs=a.crs,dst_transform=b.transform,dst_crs=b.crs,resampling=Resampling.nearest)
 overlap=int(((ov>0)&vb).sum())
 for n in ['features','rgb','valid','support_targets']:(W/n).mkdir(exist_ok=True)
 Image.fromarray(evalmask.astype(np.uint8)*255).save(W/'evaluation_footprint.png')
 write('geography.json',dict(train_scene='004',test_scene='003',train_grid=list(a.transform),test_grid=list(b.transform),CRS=b.crs.to_string(),all_003_valid_pixels=int(vb.sum()),overlap_of_full_valid_003_and004_pixels=overlap,overlap_m2=overlap*abs(b.transform.a*b.transform.e),holdout_selected_pixels=int(evalmask.sum()),holdout_area_m2=evalmask.sum()*abs(b.transform.a*b.transform.e),west_support_easting_max=cut,east_query_easting_min=cut+5,buffer_m=5,scope='Two RedEdge maps of one German field; pixel-disjoint buffered held-out eastern part. Full 003 also mapped and separately described.'))
 model=encoder.encoder('cuda');torch.set_num_threads(3);records={};emb={}
 # Read only labelled training-scene ground truth. Test labels are unavailable on this path.
 with rasterio.open(DATA/'second002_gt.tif') as gt:gt_a=gt.read()
 assert gt_a.shape[1:]==va.shape
 for scene,rs,im,vm in [('004',a,rga,va),('003',b,rgb,vb)]:
  for y in range(0,rs.height,360):
   for x in range(0,rs.width,480):
    crop=im[y:y+360,x:x+480];valid=vm[y:y+360,x:x+480]
    if not valid.any():continue
    if scene=='004' and (rs.transform.c+(x+480)*rs.transform.a>cut or valid.shape!=(360,480) or valid.mean()<.5):continue
    rid=f'{scene}_y{y}_x{x}';h,w=valid.shape
    rgb0=np.zeros((360,480,3),np.uint8);rgb0[:h,:w]=crop
    v0=np.zeros((360,480),np.uint8);v0[:h,:w]=valid
    p=W/'rgb'/f'{rid}.png';vp=W/'valid'/f'{rid}.png';fp=W/'features'/f'{rid}.pt'
    Image.fromarray(rgb0).save(p);Image.fromarray(v0*255).save(vp)
    r=dict(id=rid,split='train' if scene=='004' else 'held',scene=scene,y=y,x=x,h=h,w=w,image=str(p),image_sha256=engine.sha(p),valid_mask=str(vp),valid_sha256=engine.sha(vp))
    if scene=='004':
     t=gt_a[:,y:y+h,x:x+w];keys=np.unique((t[0].astype(np.int32)<<16)+(t[1].astype(np.int32)<<8)+t[2]);assert set(keys)<={0,0xff0000,0x00ff00},keys
     mp=W/'support_targets'/f'{rid}.png';Image.fromarray((t[0]==255).astype(np.uint8)).save(mp);r.update(mask=str(mp),mask_sha256=engine.sha(mp))
    windows=[[0,360,0,480]]+[[y0,y0+225,x0,x0+300] for y0 in (0,135) for x0 in (0,180)]
    if not fp.exists():
     inputs=torch.cat([encoder.preprocess(rgb0[y0:y1,x0:x1],'cuda') for y0,y1,x0,x1 in windows])
     with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):z=model.forward_features(inputs)[:,model.num_prefix_tokens:]
     assert z.shape==(5,1369,1024) and z.isfinite().all()
     bundle=dict(features=z.detach().cpu().half(),windows=windows,size=[360,480],source_id=rid,image_sha256=r['image_sha256'],weights_sha256=model._iaps_encoder_metadata['weights_sha256'])
     temp=fp.with_suffix('.tmp');torch.save(bundle,temp);temp.replace(fp)
    elif scene=='004':bundle=torch.load(fp,map_location='cpu',weights_only=False)
    if scene=='004':
     wv=cv2.resize(v0.astype(np.float32),(37,37),interpolation=cv2.INTER_AREA).reshape(-1);e=wv@bundle['features'][0].float().numpy();emb[rid]=e/max(np.linalg.norm(e),1e-10)
    records[rid]=r
 train=sorted(emb);assert len(train)==25
 draws={}
 for s in SEEDS:
  pool=ranked(train,'AIA-WM-pool-'+str(s))[:20];rand=ranked(pool,'AIA-WM-random-'+str(s))[:16]
  mat=np.stack([emb[i] for i in pool]);D=np.clip(1.-mat@mat.T,0,2);idx=[int(np.argmin(D.mean(1)))];remain=np.ones(len(pool),bool);remain[idx]=False
  while len(idx)<16:
   j=int(np.argmax(np.where(remain,D[:,idx].min(1),-np.inf)));idx.append(j);remain[j]=False
  draws[str(s)]=dict(pool=pool,random=rand,farthest=[pool[j] for j in idx])
 write('records.json',records)
 write('split.json',dict(source='Sa et al. 2018 Table 1, RedEdge official 003 test; spatial exclusion per geography.json',held_003=sorted(i for i in records if i.startswith('003')),supports_004=train,draws=draws,selected_budgets=[4,8,16],optimizer_seed=731,selection_features='Normalized mean DINOv3 whole-view 37x37 cell features weighted by valid fraction; medoid then farthest first',test_scores_opened=False))
 write('feature_completion.json',dict(features=len(records),unique_train=len(train),seconds=time.time()-started,weights=model._iaps_encoder_metadata['weights_sha256'],split_sha256=engine.sha(W/'split.json'),heldout_ground_truth_read=False))
 print('Ready',len(records),len(train),overlap,int(evalmask.sum()),flush=True)
if __name__=='__main__':prepare()

