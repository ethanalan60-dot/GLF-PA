"""Paired variability by support draw and survey source; optimization seeds nested in a draw."""
import os
from pathlib import Path
import json,time,sys,hashlib
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
def run():
 files=list((root/'five_draw').rglob('result.json'))
 if len(files)!=450:raise RuntimeError('Still waiting for the complete 5 x 3 x 3 x 10 matrix')
 allrows=[z for p in files for z in json.loads(p.read_bytes())['rows'] if z['arm'] in ['agreement_memory','anchor']]
 d=pd.DataFrame(allrows);d['draw']=d.draw.astype(int)
 geo=pd.read_csv(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'thesis/最终润色_20261125/源件/数据/空间与角色索引.csv'))[['image_id','orthomosaic_id','plot_id']].rename(columns={'image_id':'id'})
 d=d.merge(geo,on='id',validate='m:1');key=['K','species','arm','draw','seed','orthomosaic_id']
 u=d.groupby(key)[['tp','fp','fn']].sum().reset_index()
 dest=root/'five_draw';u.to_csv(dest/'source_counts.csv.gz',index=False)
 rng=np.random.default_rng(20261206);B=4000;all_summary=[];draw_summary=[]
 for K,t in u.groupby('K'):
  samples=np.sort(t.draw.unique());seeds=np.sort(t.seed.unique());nd=len(samples)
  assert nd==5 and len(seeds)==3 and t.species.nunique()==10
  choices=rng.integers(0,nd,(B,nd));by_draw=[];src_boot=[];coverage=[]
  for sp,g in t.groupby('species',sort=True):
   src=np.sort(g.orthomosaic_id.unique());n=len(src);coverage.append(n)
   ids=pd.MultiIndex.from_product([['anchor','agreement_memory'],samples,seeds,src],names=['arm','draw','seed','orthomosaic_id'])
   arr=g.set_index(ids.names)[['tp','fp','fn']].reindex(ids).to_numpy().reshape(2,nd,3,n,3)
   assert np.isfinite(arr).all()
   def iou(x):return np.divide(100*x[...,0],x.sum(axis=-1),out=np.full(x.shape[:-1],np.nan),where=x.sum(axis=-1)>0)
   obs=iou(arr.sum(axis=3));by_draw.append((obs[1]-obs[0]).mean(axis=1))
   counts=rng.multinomial(n,[1/n]*n,size=B)
   ab=iou(np.einsum('bi,adsiq->badsq',counts,arr))
   src_boot.append((ab[:,1]-ab[:,0]).mean(axis=(1,2)))
  deltas=np.mean(by_draw,axis=0);observed=deltas.mean()
  for i,salt in enumerate(samples):draw_summary.append([K,salt,deltas[i]])
  for sample,sim in [('support draws',deltas[choices].mean(axis=1)),('survey rasters within species',np.mean(src_boot,axis=0))]:
   lo,hi=np.quantile(sim,[.025,.975])
   identifiable=sample=='support draws' or any(n>1 for n in coverage)
   all_summary.append(dict(K=K,resampling_unit=sample,paired_delta_pp=observed,bootstrap_95_low=lo if identifiable else np.nan,bootstrap_95_high=hi if identifiable else np.nan,replicates=B if identifiable else 0,n_support_draws=nd,n_optimization_seeds=len(seeds),single_raster_taxa=sum(n==1 for n in coverage),observed_support_sd_pp=np.std(deltas,ddof=1),interval_estimable=identifiable))
 pd.DataFrame(draw_summary,columns=['K','support_salt','macro_delta_pp']).to_csv(dest/'paired_support_draws.csv',index=False)
 out=pd.DataFrame(all_summary);out.to_csv(dest/'paired_intervals.csv',index=False);print(out.round(3).to_string(index=False))
if __name__=='__main__':
 if '--wait' in sys.argv:
  while len(list((root/'five_draw').rglob('result.json')))<450:time.sleep(10)
 run()

