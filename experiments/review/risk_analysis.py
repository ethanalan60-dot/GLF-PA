from pathlib import Path
import os,sys,hashlib,json
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import numpy as np,pandas as pd
from scipy.stats import rankdata
from math import ceil
W=Path(__file__).resolve().parent;D=W.parent/'risk/data'
import pyarrow.parquet as pq
oof=pq.read_table(D/'oof_features_targets.parquet').to_pandas()
score=pd.read_csv(D/'候选区域与冻结分数.csv',float_precision='round_trip'); q=pd.read_csv(D/'全部队列.csv.gz'); init=pd.read_csv(D/'初始逐图.csv');gt=pd.read_csv(D/'区域评分像素.csv').set_index('ROI_id');Z=np.load(D/'区域外观特征.npz');vi=dict(zip(Z['ROI_id'],Z['embedding']))
names=['entropy_mean','entropy_p90','disagreement_mean','disagreement_p90','bg_affinity','fg_opposition','foreground_fraction']
def h(tag,sp,i):return int.from_bytes(hashlib.sha256(json.dumps([tag,2026112303,sp,i],ensure_ascii=False,separators=(',',':')).encode()).digest()[:8],'big')
rows=[]; noisy=[]
for (role,sp),g in score.groupby(['集合','species'],sort=False):
 g=g.reset_index(drop=True);gtg=gt.loc[g.ROI_id];ids=g.ROI_id.tolist();emb=np.stack([vi[x] for x in ids]);n=len(g);budget=ceil(.1*n)
 ref=q[(q['集合']==role)&(q['物种']==sp)&(q['方法']=='区域风险')].sort_values('名次').ROI_id.tolist()
 oo=oof[oof.species==sp];assert set(oo.image_id).isdisjoint(g.image_id)
 w=1/oo.groupby('image_id').image_id.transform('size').to_numpy();w*=len(oo)/w.sum();X=oo[names].to_numpy();mu=np.average(X,axis=0,weights=w);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w));sd[sd==0]=1
 x=(X-mu)/sd;y=oo[['fn_rate','fp_rate']].to_numpy();ym=np.average(y,axis=0,weights=w)
 base=init[(init['物种']==sp)&(init['集合']==role)][['TP','FP','FN']].sum().to_numpy()
 fp=gtg['误标'].to_numpy();fn=gtg['漏标'].to_numpy()
 for l,b,e in [(1,.8,5),(.1,.8,5),(10,.8,5),(1,.6,5),(1,1,5),(1,.8,0),(1,.8,10)]:
  pred=((g[names].to_numpy()-mu)/sd)@np.linalg.solve(x.T@(w[:,None]*x)+l*np.eye(len(names)),x.T@(w[:,None]*(y-ym)))+ym
  fg=g.foreground_fraction.to_numpy();r=(np.clip(pred[:,0],0,1-fg)+np.clip(pred[:,1],0,fg))*g.valid_pixels.to_numpy()
  if l==1:assert np.allclose(r,g.risk_pixels,rtol=2e-6,atol=.00001)
  rank=rankdata(r);rank=(rank-rank.min())/(rank.max()-rank.min())
  shared=[ids.index(i) for i in ref[4:ceil(.2*n):5]]
  if e==10:shared=shared[1::2]
  if e==0:shared=[]
  usable=np.ones(n,bool);usable[shared]=False;distance=np.ones(n);out=[]
  ties=np.array([h('break_tie',sp,i) for i in ids],dtype=np.uint64)
  for step in range(1,budget+1):
   if e and step%e==0:j=shared[step//e-1]
   else:
    acq=rank if step==1 else b*rank+(1-b)*distance;best=np.where(usable&(acq==acq[usable].max()))[0];j=best[ties[best].argmin()]
   usable[j]=False;distance=np.minimum(distance,np.clip((1-emb@emb[j])/2,0,1));out.append(j)
  if (l,b,e)==(1,.8,5):assert [ids[j] for j in out]==ref[:budget],(role,sp)
  dfn=fn[out].sum();dfp=fp[out].sum()
  rows.append([role,sp,l,b,e,budget,100*(dfn+dfp)/sum(base[1:]),100*(base[0]+dfn)/(sum(base)-dfp)])
 for method,qr in q[(q['集合']==role)&(q['物种']==sp)].groupby(['方法','重复']):
  idx=[ids.index(i) for i in qr.sort_values('名次').ROI_id];dfn=np.cumsum(fn[idx]);dfp=np.cumsum(fp[idx])
  for rate in (.5,.75,1):
   iou=100*(base[0]+rate*dfn)/(sum(base)-rate*dfp);hits=np.flatnonzero(iou>=90)
   noisy.append([role,sp,*method,rate,0 if 100*base[0]/sum(base)>=90 else int(hits[0])+1 if len(hits) else None,float(iou[budget-1])])
pd.DataFrame(rows,columns=['set','species','ridge','risk_weight','explore_every','regions','capture','iou']).to_csv(W/'sensitivity.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(noisy,columns=['set','species','method','rep','correction_rate','n90','iou10']).to_csv(W/'imperfect.csv',index=False,encoding='utf-8-sig')
