from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
W=Path(__file__).resolve().parent
if len(sys.argv)>1:
    W=Path(sys.argv[1]).resolve()
OLD=W.parent/'视野与阈值调参'
sys.path.insert(0,str(W.parent))
from stats import summarise
design=json.loads((W/'design.json').read_text('utf-8-sig'))
cfg=json.loads((OLD/'design.json').read_text('utf-8-sig'))
first=pd.read_csv(W/'inherited.csv')
space=pd.read_csv(W.parent/'spatial_overlaps.csv')
space=space[space.dev116 & space.role.eq('教师支持图')]
exclude=set(zip(space.K,space.id))
raw=[];files=sorted((W/'counts').glob('*/*/*.json'));assert len(files)==150
ids={}
for f in files:
    sp=f.parent.parent.name;k=int(f.parent.name);seed=int(f.stem)
    rows=json.loads(f.read_text('utf-8-sig'))
    tileids={r['id'] for r in rows};assert len(tileids)==len(rows)
    assert sp not in ids or ids[sp]==tileids;ids[sp]=tileids
    for subset in ['full','spatial']:
        rr=rows if subset=='full' else [r for r in rows if (k,r['id']) not in exclude]
        for fam in ['glf','aligned']:
            for key in rr[0][fam]:
                wi,ti,param=map(int,key.split('_'))
                tp,fp,fn=np.sum([r[fam][key] for r in rr],axis=0)
                raw.append((subset,k,seed,sp,fam,wi,ti,param,len(rr),tp,fp,fn,100*tp/(tp+fp+fn)))
assert len(set.union(*ids.values()))==sum(map(len,ids.values()))==116
d=pd.DataFrame(raw,columns='subset K seed species family wi ti param images TP FP FN IoU'.split())
def save(frame,name):frame.to_csv(W/(name+'.csv'),index=False,encoding='utf-8-sig')
save(d,'settings')
res=[];choices=[]
for row in first.itertuples():
    group=d[(d.K==row.K)&(d.family==row.family)&(d.wi==row.wi)&(d.ti==row.ti)]
    train=group[(group.subset=='full')&(group.species!=row.held_species)]
    assert train.groupby('param').size().eq(9*5).all() and len(train)==9*5*3
    means=train.groupby('param').IoU.mean()
    best=max(design['candidates'],key=lambda key:means.loc[key])
    choices.append([row.K,row.held_species,row.family,row.weight,row.threshold,best,*[means.loc[r] for r in design['candidates']]])
    for method,param in [('new',best),('previous',0)]:
        test=group[(group.species==row.held_species)&(group.param==param)].copy()
        assert len(test)==10
        test['run']=method;res.append(test)
sel=pd.DataFrame(choices,columns=['K','held','family','weight','threshold','choice']+[f'score_{r}' for r in design['candidates']])
save(sel,'selection')
res=pd.concat(res,ignore_index=True)
save(res,'held_scores')
q=res.pivot(index=['subset','K','species','seed'],columns=['family','run'],values='IoU')
q.columns=['_'.join(x) for x in q.columns]
q=q.reset_index()
prev=pd.read_csv(W.parent/design['additional_reference']/'paired.csv').query("subset=='full'").rename(columns={'glf_new':'glf_selected','aligned_new':'aligned_selected'})[['K','seed','species','glf_selected','aligned_selected']]
t=q[q.subset.eq('full')].merge(prev,on=['K','seed','species'],validate='one_to_one')
for m in ('glf','aligned'):assert np.allclose(t[m+'_previous'],t[m+'_selected'],rtol=0,atol=1e-10)
q['delta']=q.glf_new-q.aligned_new
q['delta_previous_DINO']=q.glf_new-q.aligned_previous
save(q,'paired')
macro=q.groupby(['subset','K','seed'],as_index=False).mean(numeric_only=True)
save(macro,'seed_macro')
sp=q[q.subset.eq('full')].groupby(['K','species'],as_index=False).agg(glf=('glf_new','mean'),aligned=('aligned_new','mean'),delta=('delta','mean'),seed_wins=('delta',lambda x:sum(x>0)))
save(sp,'species')
out=[]
for (subset,k),g in macro.groupby(['subset','K']):
    r=dict(subset=subset,K=k,glf=g.glf_new.mean(),aligned=g.aligned_new.mean(),prev_aligned=g.aligned_previous.mean(),prev_glf=g.glf_previous.mean(),seed_wins=int(sum(g.delta>0)),**summarise(g.delta))
    r['vs_stronger']=r['glf']-max(r['aligned'],r['prev_aligned']);out.append(r)
out=pd.DataFrame(out)
ref_path=design.get('additional_reference')
if ref_path:
    guide=pd.read_csv(W.parent/ref_path/'summary.csv')[['subset','K','aligned']].rename(columns={'aligned':'previous_round_tuned_DINO'})
    out=out.merge(guide,on=['subset','K'],validate='one_to_one')
    out['vs_stronger']=out['glf']-out[['aligned','prev_aligned','previous_round_tuned_DINO']].max(axis=1)
base=pd.read_csv(OLD/'paired_macro.csv')[['subset','K','aligned']].rename(columns={'aligned':'base_tuned_DINO'})
out=out.merge(base,on=['subset','K'],validate='one_to_one')
out['vs_stronger']=out['glf']-out[['aligned','prev_aligned','previous_round_tuned_DINO','base_tuned_DINO']].max(axis=1)
pool=pd.read_csv(W.parent/'视野分歧池化'/'summary.csv')[['subset','K','aligned']].rename(columns={'aligned':'pool_tuned_DINO'})
out=out.merge(pool,on=['subset','K'],validate='one_to_one')
out['vs_stronger']=out['glf']-out[['aligned','base_tuned_DINO','previous_round_tuned_DINO','pool_tuned_DINO']].max(axis=1)
save(out,'summary')
hist=pd.read_csv(OLD/'historical_seed731.csv')[['K','species','historical']]
same=q[(q.subset=='full')&(q.seed==731)].merge(hist,on=['K','species'],validate='one_to_one')
same['vs_historical']=same.glf_new-same.historical
save(same,'historical_731')
print(out.to_string(index=False))
print(sel.groupby(['K','family','choice']).size().to_string())
print(same.groupby('K')[['glf_new','historical','vs_historical']].mean().to_string())
