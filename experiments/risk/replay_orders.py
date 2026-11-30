"""Rebuild selected orders from frozen scores, image vectors and common exploration positions.
No pixels, annotations, research paths or GPU are needed. Run from the extracted source package.
"""
from pathlib import Path
import os
for x in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[x]='1'
import hashlib,json,sys
import numpy as np,pandas as pd
from scipy.stats import rankdata
def key(ns,seed,*ids):
 text=json.dumps([ns,seed,*ids],ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
 return int.from_bytes(hashlib.sha256(text).digest()[:8],'big')
def run():
 root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'data'
 regions=pd.read_csv(root/'候选区域与冻结分数.csv',float_precision='round_trip')
 qq=pd.read_csv(root/'全部队列.csv.gz');arr=np.load(root/'区域外观特征.npz')
 emb=arr['embedding'];lut={i:j for j,i in enumerate(arr['ROI_id'])};seed=2026112303
 norders=0
 for (role,s),z in regions.groupby(['集合','species'],sort=False):
  ids=z.ROI_id.tolist();ix={i:j for j,i in enumerate(ids)};vec=emb[[lut[i] for i in ids]]
  q=qq[(qq.集合==role)&(qq.物种==s)]
  original=q[(q.方法=='随机选择')&(q.重复==0)].sort_values('名次')
  share=[ix[i] for i in original.loc[original.共同探索,'ROI_id']]
  ties=np.array([key('break_tie',seed,s,i) for i in ids],dtype='uint64')
  for (method,rep),rows in q.groupby(['方法','重复'],sort=False):
   truth=[ix[i] for i in rows.sort_values('名次').ROI_id];assert truth[4::5]==share
   if method=='随机选择':
    sd=seed if rep==0 else key('review_exploit_repeat',seed,int(rep))
    free=iter(sorted(set(range(len(ids)))-set(share),key=lambda j:key('random_exploit',sd,s,ids[j])))
    ordered=[share[k//5-1] if k%5==0 else next(free) for k in range(1,len(ids)+1)]
   else:
    col={'区域风险':'risk_pixels','全图与局部分歧':'disagreement_mean','预测熵':'entropy_mean'}[method]
    rank=rankdata(z[col].to_numpy(),method='average')
    rank=(rank-rank.min())/(rank.max()-rank.min()) if rank.max()>rank.min() else np.full(len(ids),.5)
    valid=np.ones(len(ids),bool);valid[share]=False;dist=np.ones(len(ids));ordered=[]
    for k in range(1,len(ids)+1):
     if k%5==0:j=share[k//5-1]
     else:
      acq=rank if k==1 else .8*rank+.2*dist
      best=np.flatnonzero(valid&(acq==acq[valid].max()));j=best[np.argmin(ties[best])]
     ordered.append(j);valid[j]=False;dist=np.minimum(dist,np.clip((1-vec@vec[j])/2,0,1))
   assert ordered==truth,(role,s,method,rep)
   norders+=1
 print(f'{norders}条完整队列按冻结分数、外观特征和共同探索位置逐区复现。')
if __name__=='__main__':run()
