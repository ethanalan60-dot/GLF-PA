"""Report paired results averaged over the fixed roster of species and seeds."""
import csv
import json
from pathlib import Path
from statistics import mean

OUT=Path(__file__).resolve().parent
METHODS=('UNet-R34','DeepLabV3-R50')
BUDGETS=(4,8,16)
SEEDS=(731,17,42)
METRICS=('iou','dice','precision','recall')
FIELDS=[f'{prefix}_{metric}' for prefix in ('human','auto','delta') for metric in METRICS]

def read_table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def write_table(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def collect(pair_rows,direct_rows):
    split=json.loads((OUT/'划分/split.json').read_bytes())
    assert len(pair_rows)==len(split)*len(METHODS)*len(BUDGETS)*len(SEEDS)==180
    seen={(r['species'],r['model'],r['K'],r['seed']) for r in pair_rows}
    assert seen=={(s,m,k,sd) for s in split for m in METHODS for k in BUDGETS for sd in SEEDS}
    group=[];macro=[];seeds=[]
    for method in METHODS:
        for k in BUDGETS:
            subset=[r for r in pair_rows if (r['model'],r['K'])==(method,k)]
            cells=[]
            for sp in split:
                rr=[r for r in subset if r['species']==sp]
                one=dict(model=method,K=k,species=sp,train_n=len(split[sp][str(k)]['train']),test_n=len(split[sp][str(k)]['test']))
                one.update({f:mean(r[f] for r in rr) for f in FIELDS})
                one['min_seed_delta']=min(r['delta_iou'] for r in rr)
                one['max_seed_delta']=max(r['delta_iou'] for r in rr)
                cells.append(one)
            group.extend(cells)
            by_seed={}
            for sd in SEEDS:
                sr=[r for r in subset if r['seed']==sd]
                s=dict(model=method,K=k,seed=sd,**{f:mean(r[f] for r in sr) for f in FIELDS})
                seeds.append(s)
                by_seed[sd]=s['delta_iou']
            entry=dict(model=method,K=k,train_n=sum(c['train_n'] for c in cells),test_n=sum(c['test_n'] for c in cells))
            entry.update({f:mean(c[f] for c in cells) for f in FIELDS})
            entry.update(species_gain=sum(c['delta_iou']>0 for c in cells),
                         seed_min_delta=min(by_seed.values()),seed_max_delta=max(by_seed.values()))
            assert entry['test_n']==116 and abs(entry['delta_iou']-mean(by_seed.values()))<1e-8
            macro.append(entry)
    for r in macro+group+seeds:
        assert all(abs(r['delta_'+m]-(r['auto_'+m]-r['human_'+m]))<1e-8 for m in METRICS)
    dualrows=read_table(OUT/'全余图双标注评分/固定预测更换参考标签结果.csv')
    dual=[dict(model=r['model'],K=int(r['K']),**{f:float(r[f]) for f in ['human_iou','glf_iou','delta_iou_pp']})
          for r in dualrows if r['species']=='十物种宏平均']
    assert len(dual)==6 and len(direct_rows)==3
    result=dict(species=list(split),group=group,macro=macro,seeds=seeds,direct=direct_rows,dual=dual)
    (OUT/'汇总数据.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    write_table(OUT/'学生模型逐对结果.csv',pair_rows)
    write_table(OUT/'下游模型逐物种结果.csv',group)
    write_table(OUT/'下游模型逐种子宏平均.csv',seeds)
    write_table(OUT/'下游模型十物种宏平均.csv',macro)
    return result

