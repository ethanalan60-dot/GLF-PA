from pathlib import Path
import itertools,json,sys
import numpy as np,pandas as pd
from scipy.stats import t
W=Path(__file__).resolve().parent
def summarise(a):
 x=np.array(a);n=len(x);mn=x.mean();d=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n);med=np.median(x);p=np.mean([abs(np.mean(s*x))>=abs(mn)-1e-12 for s in itertools.product([-1,1],repeat=n)])
 return dict(mean=mn,median=med,low=mn-d,high=mn+d,p=p,min=x.min(),max=x.max())
def read(p):return json.loads(p.read_text('utf-8-sig'))
def iou(c):return 100*c[0]/sum(c)
def aggregate():
 rows=[]
 for p in (W/'heads').glob('*/*/*/counts.json'):
  sp,k,sd=p.parts[-4:-1];r=read(p);rows.append(dict(species=sp,K=int(k),seed=int(sd),**{a:iou(np.sum([q[a] for q in r],axis=0)) for a in ('aligned','whole','glf')}))
 df=pd.DataFrame(rows);assert len(df)==150 and df.groupby(['K','seed']).size().min()==10
 df.to_csv(W/'teacher_species_seed.csv',index=False,encoding='utf-8-sig')
 av=df.groupby(['K','seed'])[['glf','aligned','whole']].mean().reset_index();av.to_csv(W/'teacher_macro_seed.csv',index=False)
 res=[]
 for k,g in av.groupby('K'):
  for a in ['aligned','whole']:
   res.append(dict(K=k,reference=a,glf=g.glf.mean(),baseline=g[a].mean(),**summarise(g.glf-g[a])))
 for a in ['aligned','whole']:
  sub=sorted([r for r in res if r['reference']==a],key=lambda x:x['p']);cum=0
  for i,r in enumerate(sub):cum=max(cum,(3-i)*r['p']);r['holm']=min(1,cum)
 pd.DataFrame(res).to_csv(W/'teacher_paired.csv',index=False)
def student():
 old=W/'archived_students';rows=[]
 for sd in (731,17,42,103,211):
  rec=[]
  for label in ('human','glf'):
   folder=old/str(sd)/'UNet-R34/狐尾藻/K16'/label if sd in (731,17,42) else W/'students'/str(sd)/label
   rec.append(read(folder/'result.json'))
  for k in ('initial_sha256','aug_sha256','train','test'):assert rec[0][k]==rec[1][k]
  vals=[iou(np.sum([[x[k] for k in ('tp','fp','fn')] for x in q['counts']],axis=0)) for q in rec]
  rows.append([sd,*vals,vals[1]-vals[0]])
 df=pd.DataFrame(rows,columns=['seed','human','glf','diff']);df.to_csv(W/'student_seed.csv',index=False);print(summarise(df['diff']))
if __name__=='__main__':
 student()
 if len(list((W/'heads').glob('*/*/*/counts.json')))==150:aggregate()
