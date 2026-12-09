"""Freeze image-only queues before evaluating any query annotations."""
from settings import *
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(RAW/'src/study_tasks'))
import risk
import numpy as np,pandas as pd
import pyarrow.parquet as pq
import torch,cv2
from collections import Counter
torch.set_num_threads(1);cv2.setNumThreads(1)
def legacy_embedding(image,rows):
 z=risk.grid(image);v=risk.bm(risk.data()[image]['valid_mask']);weights=[]
 for r in rows:
  x,y=r['x'],r['y'];tile=np.zeros(v.shape,np.float32);tile[y:y+256,x:x+256]=v[y:y+256,x:x+256]
  weights.append(cv2.resize(tile,(37,37),interpolation=cv2.INTER_AREA).ravel())
 return risk.unit(np.asarray(weights)@z).astype('float32')
def shared_order(sp,ids,strata,available,total,namespace):
 if total==0:return []
 groups=[sorted((j for j in available if strata[j]==g),key=lambda j:risk.subseed(namespace,SEED,sp,ids[j])) for g in (0,1)]
 # Match the original largest-remainder rule, here applied to the unused common pool.
 masses=np.array([len(l)*total/len(available) for l in groups]);quota=np.floor(masses).astype(int)
 for k in sorted((0,1),key=lambda i:(-(masses[i]-quota[i]),i))[:total-int(quota.sum())]:quota[k]+=1
 usage=[0,0];order=[]
 for k in range(total):
  g=max((i for i in (0,1) if usage[i]<quota[i]),key=lambda i:((k+1)*quota[i]/total-usage[i],-i))
  order.append(groups[g][usage[g]]);usage[g]+=1
 return order
def full_orders(sp,items,emb,legacy):
 ids=[r['ROI_id'] for r in items];idx={rid:j for j,rid in enumerate(ids)};n=len(ids);end=nchoose(n,20)
 old={k:[idx[r['ROI_id']] for r in legacy if r['arm']==v] for k,v in ARMS.items()}
 assert all(len(v)==end and len(set(v))==end for v in old.values())
 shared=old['随机选择'][4::5];assert all(v[4::5]==shared for v in old.values())
 strata=np.array([r['foreground_fraction']>=.01 for r in items],int)
 unused=set(range(n))-set().union(*map(set,old.values()))
 shared+=shared_order(sp,ids,strata,unused,n//5-len(shared),'exploration')
 assert len(shared)==n//5 and len(set(shared))==len(shared)
 allow=set(range(n))-set(shared)
 tie=np.array([risk.subseed('break_tie',SEED,sp,i) for i in ids],dtype='uint64')
 def random_slots(rep,held=shared,limit=n):
  sd=SEED if rep==0 else risk.subseed('review_exploit_repeat',SEED,rep)
  available=set(range(n))-set(held);p=iter(sorted(available,key=lambda j:risk.subseed('random_exploit',sd,sp,ids[j])))
  return [held[s//5-1] if s%5==0 else next(p) for s in range(1,limit+1)]
 sets={};sens=[]
 for rep in range(REPS):
  sets['随机选择',rep]=random_slots(rep)
  sens.append(random_slots(rep,old['随机选择'][4::5],end))
 assert sets['随机选择',0][:end]==old['随机选择']
 for arm,field in [('预测熵','entropy_mean'),('全图与局部分歧','disagreement_mean'),('区域风险','risk_pixels')]:
  rank=risk.ranking([r[field] for r in items]);usable=np.zeros(n,bool);usable[list(allow)]=True;distance=np.ones(n);queue=[]
  for s in range(1,n+1):
   if s%5==0:j=shared[s//5-1]
   else:
    acq=rank if s==1 else .8*rank+.2*distance;best=np.where(usable & (acq==acq[usable].max()))[0];j=int(best[np.argmin(tie[best])])
   usable[j]=False;distance=np.minimum(distance,np.clip((1-emb@emb[j])/2,0,1));queue.append(j)
  assert queue[:end]==old[arm],(sp,arm,next((j for j in range(end) if queue[j]!=old[arm][j]),-1))
  sets[arm,0]=queue
 for q in sets.values():assert sorted(q)==list(range(n)) and q[4::5]==shared
 return sets,shared,sens
def run():
 f=ARCH/'freeze';original=read(f/'freeze.json')
 assert original['support_only_calibration'] and digest(RAW/'src/study_tasks/risk.py')==original['selection_code']
 for n,h in original['files'].items():assert digest(f/n)==h
 oldscore=pq.read_table(f/'scores_frozen.parquet').to_pandas();oldqueue=pq.read_table(f/'selected_rois.parquet').to_pandas()
 meta=[];queues=[];legacy_sens=[];audit=[]
 for role in ['训练','开发']:
  for sp,imagelist in fixed(role).items():
   model=read(f/'models'/sp/'ridge.json')
   assert model['support']==read(SPLIT)[sp]['16']['support'] and not set(imagelist)&set(model['support'])
   items=[];vectors=[]
   if role=='训练':
    for i in imagelist:
     rows=oldscore[oldscore.image_id==i].to_dict('records');items.extend(rows);vectors.append(legacy_embedding(i,rows))
    legacy=oldqueue[oldqueue.species==sp].to_dict('records')
   else:
    prot=np.load(f/'models'/sp/'prototype.npz')['prototypes']
    for i in imagelist:
     pp=risk.probs(i);ro,ve=risk.make_features(i,pp,prot,truth=None);items.extend(ro);vectors.append(ve)
     assert np.array_equal(risk.clean(pp[2],risk.bm(risk.data()[i]['valid_mask'])),risk.bm(GLF/sp/'K16'/(i+'.png')))
    fn,fp=risk.score_model(items,model['model'])
    for j,r in enumerate(items):r.update(risk_pixels=float((fn[j]+fp[j])*r['valid_pixels']),no_proto_pixels=0.0)
    legacy,_=risk.queues(sp,items,np.concatenate(vectors),True)
   emb=np.concatenate(vectors);sets,shared,sens=full_orders(sp,items,emb,legacy);cores=[r['ROI_id'] for r in items]
   for (arm,rep),ql in sets.items():
    for slot,j in enumerate(ql,1):queues.append((role,sp,arm,rep,slot,cores[j],slot%5==0))
   for rep,ql in enumerate(sens):
    legacy_sens.extend((role,sp,rep,s,cores[j]) for s,j in enumerate(ql,1))
   for r in items:
    meta.append(dict(集合=role,**{k:r[k] for k in ['species','image_id','ROI_id','x','y','valid_pixels',*risk.NAMES,'risk_pixels']}))
   audit.append(dict(集合=role,植物=sp,影像数=len(imagelist),区域数=len(items),历史规则前缀长度=nchoose(len(items),20),共享探索总数=len(shared),实测标签进入排序=False,模型摘要=digest(f/'models'/sp/'ridge.json'),原型摘要=digest(f/'models'/sp/'prototype.npz')))
   print(role,sp,len(items),'complete',flush=True)
 pd.DataFrame(meta).to_csv(OUT/'候选区域与冻结分数.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(queues,columns=['集合','物种','方法','重复','名次','ROI_id','共同探索']).to_csv(OUT/'全部队列.csv.gz',index=False,compression='gzip')
 pd.DataFrame(legacy_sens,columns=['集合','物种','重复','名次','ROI_id']).to_csv(OUT/'原20%预留规则随机复核.csv.gz',index=False,compression='gzip')
 write(OUT/'排序封存.json',dict(资料=audit,队列SHA256=digest(OUT/'全部队列.csv.gz'),分数SHA256=digest(OUT/'候选区域与冻结分数.csv'),开发标签进入拟合或选区=False))
if __name__=='__main__':run()
