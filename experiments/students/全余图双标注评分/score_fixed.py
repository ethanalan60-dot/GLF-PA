"""Keep archived CNN predictions fixed and swap the scoring annotations."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
DATA=OUT.parents[1]/'dataset'
METHODS=('UNet-R34','DeepLabV3-R50')
KEYS=('tp','fp','fn')
METRICS=('iou','dice','precision','recall')

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def dump(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)

def binary(path):
    with Image.open(path) as img:
        return np.asarray(img.convert('L'))>0

def counts(pred,ref):
    tp=int(np.count_nonzero(pred & ref))
    return dict(tp=tp,fp=int(pred.sum())-tp,fn=int(ref.sum())-tp)

def metrics(rows):
    t,p,n=(sum(x[k] for x in rows) for k in KEYS)
    return dict(iou=t/(t+p+n),dice=2*t/(2*t+p+n),precision=t/max(1,t+p),recall=t/max(1,t+n))

def score_species(sp,items,split):
    result=[]
    for k in (4,8,16):
        part=split[str(k)]
        ids=part['remainder']
        assert set(ids)==set(items)-set(part['support'])
        paths={method:HERE/'固定模型预测'/method/sp/f'K{k}' for method in METHODS}
        for p in paths.values():
            m=json.loads((p/'完成.json').read_bytes())
            assert set(m['ids'])==set(ids) and m['support']==part['support'] and m['reproduction_difference']==0
        for i in ids:
            row=items[i];v=binary(DATA/row['valid'])
            human=binary(DATA/row['mask'])&v
            pseudo=binary(OUT/'自动标注'/sp/f'K{k}'/(i+'.png'))
            assert pseudo.shape==v.shape and not (pseudo & ~v).any()
            for method,p in paths.items():
                pred=binary(p/(i+'.png'))
                assert pred.shape==v.shape and not (pred & ~v).any()
                for label,ref in [('human',human),('glf',pseudo)]:
                    result.append(dict(species=sp,K=k,model=method,id=i,plot=row['plot'],reference=label,
                                      **counts(pred,ref)))
    return result

def main():
    split=json.loads((OUT/'划分/split.json').read_bytes())
    index=read_csv(DATA/'manifest.csv')
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups=list(pool.map(lambda sp:score_species(sp,{x['id']:x for x in index if x['species']==sp},split[sp]),split))
    rows=[v for group in groups for v in group]
    assert len(rows)==(1061+1021+941)*2*2
    dump(HERE/'逐图双标注评分.csv',rows)
    grouped=[]
    for method in METHODS:
        for k in (4,8,16):
            subset=[]
            for sp in split:
                pair={label:metrics([r for r in rows if (r['species'],r['K'],r['model'],r['reference'])==
                                    (sp,k,method,label)]) for label in ('human','glf')}
                data=dict(model=method,K=k,species=sp,n=len(split[sp][str(k)]['remainder']))
                for m in METRICS:
                    data['human_'+m]=100*pair['human'][m]
                    data['glf_'+m]=100*pair['glf'][m]
                    data['delta_'+m+'_pp']=data['glf_'+m]-data['human_'+m]
                subset.append(data)
            macro=dict(model=method,K=k,species='十物种宏平均',n=sum(r['n'] for r in subset))
            for metric in METRICS:
                for key in ('human_'+metric,'glf_'+metric,'delta_'+metric+'_pp'):
                    macro[key]=mean(r[key] for r in subset)
            grouped.extend(subset+[macro])
    dump(HERE/'固定预测更换参考标签结果.csv',grouped)
    print([(r['model'],r['K'],round(r['delta_iou_pp'],3)) for r in grouped if r['species']=='十物种宏平均'])

if __name__=='__main__':main()
