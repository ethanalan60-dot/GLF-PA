import csv
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from report_results import OUT,METHODS,BUDGETS,SEEDS,METRICS,collect,read_table,write_table

cv2.setNumThreads(1)
DATA=OUT.parents[1]/'dataset'
DIR=OUT/'training/模型'
split_file=OUT/'划分/split.json'
split=json.loads(split_file.read_bytes())
bind=hashlib.sha256(split_file.read_bytes()).hexdigest()
index={r['id']:r for r in read_table(DATA/'manifest.csv')}

def binary(path):
    with Image.open(path) as im:return np.asarray(im.convert('L'))>0

def as_metrics(tp,fp,fn):
    assert tp+fp+fn>0
    return dict(iou=100*tp/(tp+fp+fn),dice=200*tp/(2*tp+fp+fn),
                precision=100*tp/max(tp+fp,1),recall=100*tp/max(tp+fn,1))

def by_species(sp):
    results=[]
    gt={};valid={}
    for i in split[sp]['4']['test']:
        row=index[i]
        valid[i]=binary(DATA/row['valid']); gt[i]=binary(DATA/row['mask'])&valid[i]
    for k in BUDGETS:
        part=split[sp][str(k)]
        for method in METHODS:
            for sd in SEEDS:
                cell=dict(species=sp,model=method,K=k,seed=sd,train_n=len(part['train']),test_n=len(part['test']))
                hashes=[]
                for src in ('human','glf'):
                    folder=DIR/str(sd)/method/sp/f'K{k}'/src
                    r=json.loads((folder/'result.json').read_bytes())
                    assert (r['species'],r['model'],r['K'],r['seed'],r['labels'])==(sp,method,k,sd,src)
                    assert r['train']==part['train'] and r['test']==part['test'] and r['support']==part['support']
                    assert r['split_sha256']==bind and r['steps']==max(300,16*math.ceil(len(part['train'])/4))
                    assert (folder/'model.pt').is_file()
                    hashes.append((r['initial_sha256'],r['aug_sha256'],r['steps']))
                    totals=np.zeros(3,dtype=np.int64)
                    assert [a['id'] for a in r['counts']]==part['test']
                    for a in r['counts']:
                        i=a['id'];path=folder/(i+'.png')
                        assert hashlib.sha256(path.read_bytes()).hexdigest()==a['png_sha256']
                        p=binary(path)
                        assert p.shape==gt[i].shape and not (p&~valid[i]).any()
                        tp=int(np.count_nonzero(p&gt[i]));fp=int(p.sum())-tp;fn=int(gt[i].sum())-tp
                        assert (tp,fp,fn,int(valid[i].sum())-tp-fp-fn)==tuple(a[x] for x in ('tp','fp','fn','tn'))
                        totals+=(tp,fp,fn)
                    pre='human' if src=='human' else 'auto'
                    cell.update({pre+'_'+m:float(v) for m,v in as_metrics(*totals).items()})
                assert hashes[0]==hashes[1]
                cell.update({'delta_'+m:cell['auto_'+m]-cell['human_'+m] for m in METRICS})
                results.append(cell)
    return results

def read_direct():
    path=OUT/'直接评价/direct_scores.csv'
    rows=read_table(path)
    out=[]
    for k in BUDGETS:
        rr=[r for r in rows if r['cohort']=='remainder' and int(r['K'])==k and r['species'] in split]
        assert {r['species'] for r in rr}==set(split) and len(rr)==10
        n=sum(int(r['n']) for r in rr)
        assert n==1101-10*k
        out.append(dict(K=k,n=n,**{m:100*mean(float(r[m]) for r in rr) for m in METRICS}))
    return out

def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        pairs=[r for group in pool.map(by_species,split) for r in group]
    data=collect(pairs,read_direct())
    archived=read_table(OUT.parent/'baselines/逐物种比较.csv')
    direct_cells=read_table(OUT/'直接评价/direct_scores.csv')
    refs=[]
    for m in METHODS:
        for k in BUDGETS:
            old=[r for r in archived if r['模型']==m and int(r['训练张数'])==k]
            direct=[r for r in direct_cells if r['species'] in split and r['cohort']=='test' and int(r['K'])==k]
            assert len(old)==len(direct)==10
            sr=next(r for r in data['seeds'] if (r['model'],r['K'],r['seed'])==(m,k,731))
            refs.append(dict(model=m,K=k,K_only_human_seed731_IoU=100*mean(float(r['IoU']) for r in old),
                             GLF_PA_teacher_seed731_IoU=100*mean(float(r['iou']) for r in direct),
                             GLF_PA_label_student_seed731_IoU=sr['auto_iou'],human_label_student_seed731_IoU=sr['human_iou']))
    write_table(OUT/'同116张上的教师与仅K人工学生参考.csv',refs)
    print(len(pairs), "paired student runs")

if __name__=="__main__": main()
