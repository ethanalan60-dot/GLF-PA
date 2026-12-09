"""One-time evaluation of sealed EWIS1 bitmaps on the 88 original expert-annotated rasters."""
from pathlib import Path
import collections,datetime,hashlib,io,json,math,sys,zipfile
import cv2,numpy as np,pandas as pd
from PIL import Image
from prepare import HERE,DATA,engine,registry,write_json
from predict import ARMS,SEEDS
METHODS=['isolated','entropy','disagreement','alternating','random'];BUDGETS=[5,10,20]
def component_counts(labs,missed,rx,ry,nx,nroi):
 lut=np.full(int(labs.max())+1,-1,np.int32);lut[missed]=np.arange(len(missed))
 if not len(missed):return np.empty((0,nroi),np.int64)
 ly,lx=np.nonzero(lut[labs]>=0);k=lut[labs[ly,lx]]*nroi+ry[ly]*nx+rx[lx]
 return np.bincount(k,minlength=len(missed)*nroi).reshape(-1,nroi)
def classify(rgba):
 a=rgba[:,:,3];visible=a>=128
 # Alternative expression for squared-distance tie-breaking avoids a float RGB distance cube.
 r,g,b=[rgba[:,:,k].astype(np.int32) for k in range(3)]
 discr=2*((255-31)*r+(127-119)*g+(14-180)*b)
 cut=(255**2+127**2+14**2)-(31**2+119**2+180**2)
 weed=visible&(discr>cut);crop=visible&~weed
 exact=(weed&(r==255)&(g==127)&(b==14))|(crop&(r==31)&(g==119)&(b==180))
 return weed,crop,dict(visible=int(visible.sum()),non_exact_rgb_visible=int((visible&~exact).sum()),partially_transparent=int(((a>0)&(a<255)).sum()),weed=int(weed.sum()),crop=int(crop.sum()),background=int((~visible).sum()))
def compression(nsmall,n):
 a=np.arange(nsmall,dtype=np.int32)[None,:].astype(np.float32)
 idx=np.rint(cv2.resize(a,(n,1),interpolation=cv2.INTER_NEAREST_EXACT)).astype(np.int32)[0]
 assert np.array_equal(np.unique(idx),np.arange(nsmall))
 return idx,np.flatnonzero(np.r_[True,idx[1:]!=idx[:-1]])
def reduce_native(raw,sy,sx):
 return np.add.reduceat(np.add.reduceat(raw,sx,axis=1,dtype=np.int32),sy,axis=0,dtype=np.int32)
def orders(g,i):
 def rank(by):return g.sort_values(by+['y','x'],ascending=[False]*len(by)+[True,True]).region.tolist()
 ip=rank(['proposal','entropy']);ep=rank(['entropy']);dp=rank(['disagreement']);q=[];seen=set()
 for j in range(len(ip)):
  pk=next(a for a in (ip if j%2==0 else ep) if a not in seen);q.append(pk);seen.add(pk)
 for name,queue in [('isolated',ip),('entropy',ep),('disagreement',dp),('alternating',q)]:yield name,0,queue
 for rep in range(32):
  seed=int.from_bytes(hashlib.sha256(f'EWIS1-occurrence|{i}|{rep}'.encode()).digest()[:8],'little')
  yield 'random',rep,np.random.default_rng(seed).permutation(len(ip)).tolist()
def reviews(i,s,anchor,queue,m,truth,missed_labels,areas,raster,rx,ry,sy,sx,xi,yi):
 # Region counts sum native-pixel areas from their unique corresponding processed-grid cells.
 h,w=m.shape;ys=np.arange(0,h,150);xs=np.arange(0,w,150);reg=lambda x:reduce_native(x,ys,xs).ravel().astype(np.int64)
 wt,wt_total=truth,raster;regtotal=reg(wt_total);initial_positive=int((wt_total*m).sum())
 fp=reg((wt_total-wt)*m);fn=reg(wt*~m);tp=int(np.sum(wt*m,dtype=np.int64));fp_sum=fp.sum();fn_sum=fn.sum()
 native=m[yi[:,None],xi[None,:]];overlap=np.bincount(missed_labels[native],minlength=len(areas));missed=np.flatnonzero((areas>=256)&(overlap==0)&(np.arange(len(areas))>0))
 comp=component_counts(missed_labels,missed,rx,ry,len(xs),len(xs)*len(ys));assert np.array_equal(comp.sum(axis=1),areas[missed])
 rows=[]
 for name,rep,ordered in orders(queue,i):
  for pct in BUDGETS:
   chosen=ordered[:math.ceil(len(ordered)*pct/100)];fpc=fp[chosen].sum();fnc=fn[chosen].sum();new_tp=tp+fnc;new_fp=fp_sum-fpc;new_fn=fn_sum-fnc
   half=int(np.sum(2*comp[:,chosen].sum(axis=1)>=areas[missed]))
   rows.append((i,s,anchor,name,rep,pct,len(chosen),len(ordered),regtotal[chosen].sum(),regtotal.sum(),len(missed),half,new_tp,new_fp,new_fn,100*abs(initial_positive-fpc+fnc-wt.sum())/regtotal.sum()))
 return rows
def check_synthetic():
 y=np.array([[0,1,1,0,1],[1,1,0,1,0],[0,0,1,1,1]],bool);s=np.zeros((2,3),np.uint8);s[0,1]=s[1,2]=1
 xi,sx=compression(3,5);yi,sy=compression(2,3);q=reduce_native(y,sy,sx);ext=cv2.resize(s,(5,3),interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
 assert int((q*s).sum())==np.sum(ext&y) and q.sum()==y.sum()
 rgba=np.array([[[255,127,14,255],[31,119,180,255],[255,127,14,0],[253,128,15,160]]],np.uint8);a,b,v=classify(rgba);assert a.tolist()==[[True,False,False,True]] and b.sum()==1 and v['non_exact_rgb_visible']==1
 # Two omitted components are repaired on a native grid with a clipped edge region.
 native=np.zeros((360,360),bool);native[:20,:20]=1;native[-15:,-15:]=1
 _,lab,st,_=cv2.connectedComponentsWithStats(native.astype(np.uint8),connectivity=4)
 z=np.arange(360,dtype=np.int32);g=pd.DataFrame([(k,a,b,1. if k==0 else 0.,0.,0.) for k,(a,b) in enumerate((a,b) for a in range(0,360,150) for b in range(0,360,150))],columns=['region','y','x','proposal','entropy','disagreement'])
 rr=reviews('synthetic',1,'fixed',g,np.zeros_like(native),native.astype(np.int32),lab,st[:,4],np.ones_like(native,dtype=np.int32),z//150,z//150,z,z,z,z)
 rec=next(t for t in rr if t[3]=='isolated' and t[5]==5)
 assert list(rec[6:15])==[1,9,22500,129600,1,1,400,0,225]
 synthetic_mask=np.array([[0,1],[1,0]],np.uint8);native_up=cv2.resize(synthetic_mask,(5,3),interpolation=cv2.INTER_NEAREST_EXACT);xi,_=compression(2,5);yi,_=compression(2,3)
 assert np.array_equal(native_up,synthetic_mask[yi[:,None],xi[None,:]])
def run():
 check_synthetic();signed=HERE/'final_external_method_lock.json';seal=HERE/'prediction_seal.json'
 if not signed.exists() or not seal.exists():raise RuntimeError('Both final development method selection and complete sealed predictions are required.')
 lock=json.loads(signed.read_text('utf8'));roster=registry();snapshot=json.loads(seal.read_text('utf8'))
 assert lock['roster_sha256']==engine.sha(HERE/'external_roster.csv') and lock['prediction_plan_sha256']==engine.sha(HERE/'prediction_plan.json') and lock['scorer_sha256']==engine.sha(Path(__file__))
 assert lock['crop_attribution_sha256']==engine.sha(HERE/'field_crop_provenance.csv') and lock['selection_record_sha256']==engine.sha(Path(lock['selection_record']))
 assert lock['primary_candidate'] in ('combined','shared_combined') and snapshot['total_predictions']==len(roster)*len(ARMS)*len(SEEDS) and snapshot['prediction_plan']==lock['prediction_plan_sha256']
 assert [a['id'] for a in roster]==[a['id'] for a in snapshot['images']]
 for row,sealrow in zip(roster,snapshot['images']):
  folder=HERE/'outputs'/row['id'];assert engine.sha(folder/'hashes.json')==sealrow['sha']
  hashes=json.loads((folder/'hashes.json').read_text('utf8'))
  assert set(hashes)=={f's{s}_{a}.png' for a in ARMS for s in SEEDS}|{'review_scores.csv'}
  for f,h in hashes.items():assert engine.sha(folder/f)==h
 zmeta=json.loads((DATA/'published_files.json').read_text('utf8'))
 expected=next(r['content_details']['sha256_hash'] for r in zmeta if r['filename']=='masks.zip')
 assert engine.sha(DATA/'masks.zip')==expected
 root=HERE/'scores';root.mkdir(exist_ok=True)
 exp=DATA/'FIRST_EWIS1_LABEL_EXPOSURE.json'
 if exp.exists():
  prev=json.loads(exp.read_text('utf8'));assert prev['seal_sha256']==engine.sha(seal) and prev['lock_sha256']==engine.sha(signed) and prev['scorer']==engine.sha(Path(__file__))
 else:
  with exp.open('x',encoding='utf8') as f:json.dump(dict(source='First original mask decoding for this project and fixed evaluation',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seal_sha256=engine.sha(seal),lock_sha256=engine.sha(signed),scorer=engine.sha(Path(__file__))),f,indent=2)
 header=pd.read_csv(HERE/'rgb_headers.csv').set_index('id',verify_integrity=True)
 cv2.setNumThreads(3);man=pd.read_csv(HERE/'external_roster.csv');summ=[];reviews_all=[];meta=[]
 cases={min(row['id'] for row in roster if row['crop_in_filename']==crop) for crop in ['Maize','Sorghum']}

 with zipfile.ZipFile(DATA/'masks.zip') as archive:
  for j,row in enumerate(roster):
   i=row['id'];out=root/i;out.mkdir(exist_ok=True);target=out/'done.json'
   if not target.exists():
    with Image.open(io.BytesIO(archive.read(row['mask_member']))) as im:rgba=np.asarray(im.convert('RGBA'))
    wt,cr,info=classify(rgba);raw_h,raw_w=wt.shape;assert (raw_h,raw_w)==tuple(header.loc[i,['original_height','original_width']]);del rgba
    folder=HERE/'outputs'/i;sv=np.asarray(Image.open(folder/f's{SEEDS[0]}_whole.png')).shape;H,W=sv
    xi,sx=compression(W,raw_w);yi,sy=compression(H,raw_h);rx=xi//150;ry=yi//150;nr=raw_h*raw_w
    ny=np.diff(np.r_[sy,raw_h]);nx=np.diff(np.r_[sx,raw_w]);n=(ny[:,None]*nx).astype('int32');w=reduce_native(wt,sy,sx);c=reduce_native(cr,sy,sx);npix=int(w.sum());ncrop=int(c.sum());assert n.sum()==nr and npix==info['weed'] and ncrop==info['crop']
    if i in cases:
     cy,cx=raw_h//2,raw_w//2;box=np.s_[cy-750:cy+750,cx-750:cx+750];Image.fromarray(wt[box]).save(out/'reference_weed_center1500.png')
     Image.fromarray(cr[box]).save(out/'reference_crop_center1500.png')
    _,labels,st,_=cv2.connectedComponentsWithStats(wt.astype(np.uint8),connectivity=4);areas=st[:,4];pack=[];review_rows=[];g=pd.read_csv(folder/'review_scores.csv')
    for s in SEEDS:
     for arm in ARMS:
      m=np.asarray(Image.open(folder/f's{s}_{arm}.png')).astype(bool);assert m.shape==sv
      tp=int(np.sum(w,where=m,dtype=np.int64));pp=int(np.sum(n,where=m,dtype=np.int64));cfp=int(np.sum(c,where=m,dtype=np.int64))
      pack.append((i,s,arm,tp,pp-tp,npix-tp,cfp,ncrop,npix,pp,nr,100*(pp-npix)/nr))
      if arm==lock['primary_candidate']:
       review_rows.extend(reviews(i,s,arm,g[(g.seed==s)&(g.anchor==arm)],m,w,labels,areas,n,rx,ry,sy,sx,xi,yi))
    pd.DataFrame(pack,columns=['id','seed','method','tp','fp','fn','crop_fp','crop_pixels','target_pixels','prediction_pixels','valid_pixels','cover_error_pp']).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(review_rows,columns=['id','seed','anchor','policy','rep','budget','n_selected','n_regions','review_pixels','valid_pixels','n_missed','n_recovered','tp','fp','fn','cover_mae_pp']).to_csv(out/'review.csv',index=False)
    engine.atomic_json(target,dict(id=i,**info))
   meta.append(json.loads(target.read_text('utf8')));summ.append(pd.read_csv(out/'metrics.csv'));reviews_all.append(pd.read_csv(out/'review.csv'));write_json('score_progress.json',dict(done=j+1,of=len(roster)));print(j+1,i,flush=True)
 f=pd.concat(summ).merge(man[['id','date','acquisition_code','crop_in_filename']],on='id',validate='m:1');f=f.merge(pd.read_csv(HERE/'field_crop_provenance.csv')[['id','field','project_crop','type_evidence']],on='id',validate='m:1');f['cover_abs_pp']=f.cover_error_pp.abs();f.to_csv(root/'images.csv.gz',index=False)
 def grouped(cols):
  g=f.groupby(cols)[['tp','fp','fn','crop_fp','crop_pixels','target_pixels','prediction_pixels','valid_pixels']].sum();g['IoU_pct']=100*g.tp/(g.tp+g.fp+g.fn);g['recall_pct']=100*g.tp/g.target_pixels;g['precision_pct']=100*g.tp/g.prediction_pixels;g['crop_fpr_pct']=100*g.crop_fp/g.crop_pixels;g['mean_absolute_tile_cover_error_pp']=f.groupby(cols).cover_abs_pp.mean();g['images']=f.groupby(cols).size();return g
 for name,cols in [('by_draw',['seed','method']),('by_group',['acquisition_code','seed','method']),('by_date',['date','seed','method']),('by_crop_named',['crop_in_filename','seed','method']),('by_project_crop',['project_crop','seed','method']),('by_field',['field','seed','method'])]:grouped(cols).to_csv(root/(name+'.csv'))
 dg=grouped(['seed','method']);dg.groupby('method')[['IoU_pct','recall_pct','precision_pct','crop_fpr_pct','mean_absolute_tile_cover_error_pp']].agg(['mean','std']).to_csv(root/'draw_summary.csv')
 d=pd.concat(reviews_all);d.to_csv(root/'review_by_image.csv.gz',index=False);grp=d.groupby(['seed','policy','rep','budget']);u=grp[['tp','fp','fn','n_missed','n_recovered','n_selected','n_regions','review_pixels','valid_pixels']].sum();u['IoU_pct']=100*u.tp/(u.tp+u.fp+u.fn);u['recovery_pct']=100*u.n_recovered/u.n_missed;u['review_area_pct']=100*u.review_pixels/u.valid_pixels;u['mean_absolute_tile_cover_error_pp']=grp.cover_mae_pp.mean();u.to_csv(root/'review_by_draw_rep.csv');u.groupby(['policy','budget']).mean().to_csv(root/'review_summary.csv')
 pd.DataFrame(meta).to_csv(root/'mask_decoding_counts.csv',index=False);write_json('score_completion.json',dict(images=len(roster),raw_reference_pixels=int(f.query("seed==17 and method=='whole'").valid_pixels.sum()),individual_model_predictions=len(f),first_exposure_marker=str(exp),primary_candidate=lock['primary_candidate'],score_sha256=engine.sha(Path(__file__))))
if __name__=='__main__':
 if '--synthetic' in sys.argv:check_synthetic()
 else:run()
