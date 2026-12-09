"""Paired, post-hoc re-read of stored N/E (no fit, no threshold search)."""
from common import *
import io,zipfile,sys
from rasterio.io import MemoryFile
def comparisons(n,e,r,f,linear):
 n,e,r=(np.asarray(a,np.float32) for a in (n,e,r))
 for label,w in [('fixed',.5),('morph',f)]:
  p=np.clip((1-w)*n+w*e,0,1)
  yield label+'_unconditional',p
  yield label+'_conditional',(p+r)*.5 if linear else p
def add(rows,ctx,tile,n,e,r,f,linear,y,v,expected=None):
 for arm,p in comparisons(n,e,r,f,linear):
  m=p>=.5
  if expected is not None and arm=='morph_conditional':
   assert np.array_equal(m&v,expected&v),(ctx,tile,'archived mask mismatch')
  t,fp,fn=count(m,y,v)
  rows.append(dict(**ctx,tile=tile,arm=arm,tp=t,fp=fp,fn=fn,valid=int(v.sum()),f=f,architecture='linear' if linear else 'mlp'))
def domestic(rows):
 meta=csvread(DATA/'manifest.csv').set_index('id');bindings=csvread(REV/'bindings.csv').query("arm=='kcenter'")
 for key,g in bindings.groupby('head_key'):
  fold=REV/'fourteen_conditional'/key;info=js(fold/'finished.json');rid=js(fold/'ridge_binding.json')
  for tile in info['query_tiles']:
   u=meta.loc[tile];y=fg(DATA/u['mask']);v=fg(DATA/u.valid)
   with np.load(fold/(tile+'_component_probabilities.npz')) as z,np.load(fold/(tile+'.npz')) as m:
    ref=np.unpackbits(m['spatial_conditional'],count=v.size).reshape(v.shape).astype(bool)
    for row in g.itertuples():
     ctx=dict(dataset='Domestic review',species=row.species,K=row.K,draw=row.salt,seed=row.optimizer_seed,selection='farthest',model=key)
     add(rows,ctx,tile,z['near'],z['fine_edge'],z['ridge'],info['shape_fraction'],rid['architecture']=='linear',y,v,ref)
def maize(rows):
 plan=js(WG/'protocol.json');rec=js(WG/'records.json');share=csvread(WG/'shape/per_tile.csv').groupby(['K','seed']).share.first()
 wgbase=ROOT/'三物种自动标注与实验_20261108/论文实验_20261108/public_data/WeedsGalore'
 idx=csvread(wgbase/'manifest.csv').set_index('id')
 for tile in plan['query']:
  y=img(wgbase/'extracted/weedsgalore-dataset'/idx.loc[tile,'semantics'])>=2;v=np.ones_like(y,bool)
  with np.load(WG/'ridge'/(tile+'.npz')) as rr:
   keys=rr['keys'].tolist();rp=rr['native_probability']
  for k in plan['budgets']:
   for seed in plan['seeds']:
    key=f's{seed}_k{k}';arch=js(WG/'runs'/(key+'_soft')/'training_info.json')['config']['architecture']
    n=np.load(WG/'native_near'/key/'five'/(tile+'.npy'));e=np.load(WG/'native_probability'/key/'five'/(tile+'.npy'));r=rp[keys.index(key),0]
    add(rows,dict(dataset='WeedsGalore',species='Weed union',K=k,draw=seed,seed=seed,selection='source',model=key),tile,n,e,r,float(share[k,seed]),arch=='linear',y,v)
def beet(rows):
 rec=js(WM/'records.json');par=js(WM/'blind/dino/models.json');foot=fg(WM/'evaluation_footprint.png')
 with zipfile.ZipFile(WORK/'01_datasets/weedmap/003.zip') as z,MemoryFile(z.read('003/groundtruth/second001_gt.tif')) as mem,mem.open() as ds:truth=ds.read(1)==255
 for tile in js(WM/'split.json')['held_003']:
  info=rec[tile];y0,x0,h,w=(info[t] for t in ('y','x','h','w'));y=truth[y0:y0+h,x0:x0+w];v=foot[y0:y0+h,x0:x0+w]
  with np.load(WM/'blind/ridge'/(tile+'.npz')) as z:keys=z['keys'].tolist();rp=z['native_probability']
  for group in ['branches','multiseed']:
   folder=WM/'blind'/group
   with np.load(folder/(tile+'.npz')) as z:models=z['keys'].tolist()
   src=np.load(folder/'continuous'/(tile+'.npy'),mmap_mode='r')
   for j,key in enumerate(models):
    base=key.split('_o')[0];d,k,sel=base.split('_');seed=int(key.split('_o')[1]) if '_o' in key else 731
    arch=js(WM/'runs'/key/'soft/training_info.json')['config']['architecture']
    ctx=dict(dataset='WeedMap',species='Weed union',K=int(k[1:]),draw=int(d[1:]),seed=seed,selection=sel,model=key)
    n,e=src[j,:2,:h,:w];r=rp[keys.index(base),0,:h,:w]
    add(rows,ctx,tile,n,e,r,par[base]['share'],arch=='linear',y,v)
def run(key):
 rows=[];{'domestic':domestic,'maize':maize,'beet':beet}[key](rows)
 raw=pd.DataFrame(rows);raw.to_csv(STRICT/(key+'_tile_counts.csv.gz'),index=False)
 keys=['dataset','species','K','draw','seed','selection','model','architecture','f','arm']
 agg=raw.groupby(keys,as_index=False)[['tp','fp','fn']].sum();agg['IoU']=100*agg.tp/(agg.tp+agg.fp+agg.fn)
 if key in ['maize','beet']:
  ref=(csvread(WG/'matched_points/by_draw.csv').query("arm=='shared_combined_ridge_linear' and operating=='fixed'").set_index(['K','seed']) if key=='maize' else csvread(WM/'formal/all_models.csv').query("method=='cm_shared_combined_ridge_linear_fixed' and scope=='buffered'").set_index('model'))
  for j in agg.query("arm=='morph_conditional'").itertuples():
   a=ref.loc[(j.K,j.seed) if key=='maize' else j.model]
   assert (j.tp,j.fp,j.fn)==(a.tp,a.fp,a.fn),(j,a)
 putcsv(agg,STRICT/(key+'_cells.csv'))
 piv=agg.pivot(index=keys[:-1],columns='arm',values='IoU').reset_index()
 for mode in ['conditional','unconditional']:piv['delta_'+mode]=piv['morph_'+mode]-piv['fixed_'+mode]
 putcsv(piv,STRICT/(key+'_paired.csv'))
 means=piv.groupby(['dataset','selection','K'],as_index=False)[['fixed_conditional','morph_conditional','delta_conditional','fixed_unconditional','morph_unconditional','delta_unconditional']].mean();putcsv(means,STRICT/(key+'_summary.csv'));print(means.to_string(index=False),flush=True)
if __name__=='__main__':run(sys.argv[1])

