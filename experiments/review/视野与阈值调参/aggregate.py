from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
W = Path(__file__).resolve().parent
sys.path.insert(0, str(W.parent))
from stats import summarise
cfg = json.loads((W/'design.json').read_text('utf-8-sig'))
ARCH = W.parents[1]/'baselines'
overlap_src = (W.parent/'spatial_overlaps.csv')
overlap = pd.read_csv(overlap_src)
overlap = overlap[overlap.dev116 & overlap.role.eq('教师支持图')]
excluded = set(zip(overlap.K,overlap.id))
raw = []
ids = {}
sources = sorted((W/'counts').glob('*/*/*.json'))
assert len(sources)==150
for path in sources:
    sp,k,seed = path.parent.parent.name,int(path.parent.name),int(path.stem)
    rr = json.loads(path.read_text('utf-8-sig'))
    these = {r['id'] for r in rr}
    assert len(these)==len(rr)
    if sp in ids: assert these==ids[sp]
    ids[sp] = these
    for subset in ('full','spatial'):
        part = rr if subset=='full' else [r for r in rr if (k,r['id']) not in excluded]
        for family,weights in cfg['methods'].items():
            arr = np.array([r[family] for r in part],dtype=np.int64).sum(axis=0)
            for wi,weight in enumerate(weights):
                for ti,threshold in enumerate(cfg['thresholds']):
                    tp,fp,fn = arr[wi,ti]
                    raw.append([subset,sp,k,seed,family,wi,ti,weight,threshold,len(part),tp,fp,fn,100*tp/(tp+fp+fn)])
assert sum(map(len,ids.values()))==len(set.union(*ids.values()))==116
f = pd.DataFrame(raw,columns='subset species K seed family wi ti weight threshold images TP FP FN IoU'.split())
def save(frame,name):
    frame.to_csv(W/(name+'.csv'),index=False,encoding='utf-8-sig')
save(f,'all_settings')
out=[]; selection=[]
for (k,family), group in f[f.subset.eq('full')].groupby(['K','family']):
    for held in sorted(ids):
        tuning = group[group.species.ne(held)]
        assert tuning.species.nunique()==9 and len(tuning)==9*5*9
        best = (tuning.groupby(['wi','ti'],as_index=False).IoU.mean()
                .sort_values(['IoU','wi','ti'],ascending=[False,True,True]).iloc[0])
        wi,ti = int(best.wi),int(best.ti)
        selection.append([k,family,held,wi,ti,cfg['methods'][family][wi],cfg['thresholds'][ti],best.IoU])
        for typ,(a,b) in {'selected':(wi,ti),'fixed':(0,0)}.items():
            v = f[(f.K==k)&(f.species==held)&(f.family==family)&(f.wi==a)&(f.ti==b)].copy()
            v['setting'] = typ
            out.append(v)
save(pd.DataFrame(selection,columns='K family held_species wi ti weight threshold tuning_IoU'.split()),'chosen_on_other_nine')
scores=pd.concat(out,ignore_index=True)
save(scores,'held_scores')
def wide(d,keys):
    return d.pivot(index=keys,columns=['family','setting'],values='IoU')
av=scores.groupby(['subset','K','seed','family','setting'],as_index=False).IoU.mean()
q=wide(av,['subset','K','seed'])
summary=[]
for (sub,k),g in q.groupby(level=['subset','K']):
    glf=g['glf','selected']; aligned=g['aligned','selected']
    diff=glf-aligned
    summary.append(dict(subset=sub,K=k,glf=glf.mean(),aligned=aligned.mean(),fixed_glf=g['glf','fixed'].mean(),
                        fixed_aligned=g['aligned','fixed'].mean(),seed_wins=int((diff>0).sum()),**summarise(diff)))
summ=pd.DataFrame(summary)
for sub,g in summ.groupby('subset'):
    ordered=g.p.sort_values().index
    summ.loc[ordered,'holm']=np.minimum(1,np.maximum.accumulate([summ.at[i,'p']*(3-j) for j,i in enumerate(ordered)]))
save(summ,'paired_macro')
matched = wide(scores[scores.subset.eq('full')],['species','K','seed'])
matched.columns = ['_'.join(pair) for pair in matched.columns]; matched = matched.reset_index()
matched['delta'] = matched.glf_selected-matched.aligned_selected
save(matched,'paired_species_seed')
spmean=matched.groupby(['species','K'],as_index=False).agg(glf=('glf_selected','mean'),aligned=('aligned_selected','mean'),delta=('delta','mean'),seed_wins=('delta',lambda x:int(sum(x>0))))
save(spmean,'species_means')
h = pd.read_csv(ARCH/'逐物种比较.csv').query("模型=='DINOv3'").rename(columns={'物种':'species','训练张数':'K','IoU':'historical'})
same = matched[matched.seed.eq(731)].merge(h[['species','K','historical']],on=['species','K'],validate='one_to_one')
same.historical *= 100
same['vs_historical'] = same.glf_selected-same.historical
save(same,'historical_seed731')
print(summ.to_string(index=False))
print(same.groupby('K')[['glf_selected','historical','vs_historical']].mean().to_string())
print(spmean[spmean.K.eq(16)].to_string(index=False))
