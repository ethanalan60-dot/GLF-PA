"""Freeze orders from scores, then replay exact edits from measured native mask errors."""
import os
from pathlib import Path
import numpy as np,pandas as pd,cv2,json,hashlib,time,sys
from PIL import Image
out=Path(__file__).resolve().parent
root=out.parents[2]
def rngkey(s):return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8],'little')
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def plane(path):return np.array(Image.open(path).convert('L'))>0
def queue(s,sp):
 n=len(s);keys=[f'{sp}|{row.tile}|{row.y}|{row.x}' for row in s.itertuples()]
 tie=np.asarray([rngkey('tie'+k) for k in keys]);sort=lambda score:np.lexsort((tie,-score))
 entries={('entropy',0):sort(s.entropy.to_numpy()),('disagreement',0):sort(s.view_difference.to_numpy())}
 for j in range(32):entries['random',j]=np.argsort([rngkey(f'random{j}'+k) for k in keys])
 signed=s.signed.to_numpy(); uncertainty=s.uncertainty.to_numpy()
 residual=s.groupby('tile').signed.transform('sum').to_numpy()
 tile=s.tile.to_numpy();used=np.zeros(n,bool); order=[]
 for j in range(n):
  utility=np.abs(residual)-np.abs(residual-signed)+.1*uncertainty
  utility[used]=-np.inf
  k=sort(utility)[0];order.append(k);used[k]=True;residual[tile==tile[k]]-=signed[k]
 entries['signed area',0]=np.array(order)
 assert all(len(set(o))==n for o in entries.values())
 return entries
def run(variant='base'):
 bindings=pd.read_csv(out/'bindings.csv');meta=pd.read_csv(root/'dataset/manifest.csv').set_index('id');spec=read(out/'freeze.json')
 geo=pd.read_csv(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'thesis/最终润色_20261125/源件/数据/空间与角色索引.csv')).set_index('image_id')
 tables=out/('evaluations' if variant=='base' else 'evaluations_'+variant);tables.mkdir(exist_ok=True)
 for key in bindings.head_key.unique():
  folder=out/('predictions' if variant=='base' else variant)/key
  if not (folder/'finished.json').exists():continue
  t=tables/key;t.mkdir(exist_ok=True)
  if (t/'result.csv.gz').exists():continue
  info=read(folder/'finished.json');sp=info['species'];scores=pd.read_csv(folder/'region_scores.csv.gz')
  queues=[];methods={}
  for mode,s in scores.groupby('readout'):
   s=s.sort_values(['tile','y','x']).reset_index(drop=True);orders=queue(s,sp);
   if (folder/'additional_orders.csv.gz').exists():
    alt=pd.read_csv(folder/'additional_orders.csv.gz');alt=alt[alt.readout==mode]
    for (policy,rep),g in alt.groupby(['policy','rep']):
     order=g.sort_values('rank').region_index.to_numpy();assert sorted(order)==list(range(len(s)));orders[policy,rep]=order
   methods[mode]=(s,orders)
   for (policy,rep),ix in orders.items():
    queues.append(pd.DataFrame(dict(readout=mode,policy=policy,rep=rep,rank=np.arange(len(ix))+1,region_index=ix)))
  pd.concat(queues).to_csv(t/'orders.csv.gz',index=False)
  results=[]
  for mode,(s,orders) in methods.items():
   count=len(s);tiles=sorted(s.tile.unique());ti=s.tile.map({k:j for j,k in enumerate(tiles)}).to_numpy()
   fn=np.zeros(count,dtype=int);fp=fn.copy();initial=[];gt_miss=[];component_weights=[]
   for j,i in enumerate(tiles):
    valid=plane(root/'dataset'/meta.loc[i,'valid']);gt=plane(root/'dataset'/meta.loc[i,'mask'])&valid
    with np.load(folder/(i+'.npz')) as file:pred=np.unpackbits(file[mode],count=valid.size).reshape(valid.shape).astype(bool)
    assert not (pred&~valid).any()
    pixel=abs(geo.loc[i,'gsd_x_m']*geo.loc[i,'gsd_y_m'])
    tp=int((gt&pred).sum());fneg=int((gt&~pred).sum());fpos=int((pred&~gt).sum())
    initial.append((tp,fneg,fpos,valid.sum(),pixel))
    n,labels,stats,_=cv2.connectedComponentsWithStats(gt.astype('uint8'),connectivity=4)
    seen=np.bincount(labels[pred],minlength=n)>0;miss=np.flatnonzero((~seen)&(np.arange(n)>0)&(stats[:,cv2.CC_STAT_AREA]>=256))
    sizes=stats[miss,cv2.CC_STAT_AREA];gt_miss.extend(sizes)
    local=np.zeros((len(miss),count),dtype=np.int32)
    for k,row in s[s.tile==i].iterrows():
     sl=np.s_[int(row.y):int(row.y)+256,int(row.x):int(row.x)+256];fn[k]=(gt[sl]&~pred[sl]).sum();fp[k]=(pred[sl]&~gt[sl]).sum()
     assert np.isclose(valid[sl].sum()*pixel,row.area)
     if len(miss):local[:,k]=np.bincount(labels[sl].ravel(),minlength=n)[miss]
    component_weights.append(local)
   coverage=np.concatenate(component_weights);gt_miss=np.array(gt_miss)
   base=np.array(initial);pixel=base[:,4,None];n=len(tiles)
   for (policy,rep),ix in orders.items():
    # Keep whole-only, GLF and aligned branches matched for the effect of each stage.
    fnc=np.zeros((n,count+1),dtype=np.int64);fpc=np.zeros_like(fnc)
    k=np.arange(1,count+1);fnc[ti[ix],k]=fn[ix];fpc[ti[ix],k]=fp[ix]
    fnc=fnc.cumsum(axis=1);fpc=fpc.cumsum(axis=1)
    tp=base[:,0,None]+fnc;fn1=base[:,1,None]-fnc;fp1=base[:,2,None]-fpc;union=tp+fn1+fp1
    signed=(fp1-fn1)*pixel;covers=np.abs(signed)/(base[:,3,None]*pixel)*100
    sum_tp=tp.sum(axis=0);sum_union=union.sum(axis=0);validarea=np.r_[0,s.area.to_numpy()[ix].cumsum()]
    visits=np.r_[0,np.r_[1,ti[ix][1:]!=ti[ix][:-1]].cumsum()]
    recovered=(np.c_[np.zeros(len(gt_miss)),coverage[:,ix].cumsum(axis=1)]>=.5*gt_miss[:,None]).sum(axis=0)
    checkpoints=[('budget',v,(count*v+99)//100) for v in [0,5,10,15,20,30]]
    for lev in [85,90,95]:
     for endpoint,hit in [('pooled',100*sum_tp>=lev*sum_union),('all tiles',((union>0)&(100*tp>=lev*union)).all(axis=0))]:
      indices=np.flatnonzero(hit);checkpoints.append((endpoint,lev,int(indices[0]) if len(indices) else None))
    for endpoint,level,c in checkpoints:
     row=dict(head=key,species=sp,K=info['K'],readout=mode,policy=policy,rep=rep,endpoint=endpoint,level=level,regions=c,tiles=n,initial_support_area_m2=info['support_area_m2'],attainable=c is not None,missed_components=len(gt_miss))
     if c is not None:row.update(tp=int(sum_tp[c]),union=int(sum_union[c]),pooled_IoU=100*sum_tp[c]/sum_union[c],review_m2=validarea[c],visits=int(visits[c]),tile_mae_m2=np.abs(signed[:,c]).mean(),rmse_m2=np.sqrt((signed[:,c]**2).mean()),coverage_mae_pp=covers[:,c].mean(),tile_signed_bias_sum_m2=signed[:,c].sum(),recovered_half=int(recovered[c]))
     results.append(row)
  temp=t/'result.partial.gz';pd.DataFrame(results).to_csv(temp,index=False);temp.replace(t/'result.csv.gz');print(sp,info['K'],key[:8],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

