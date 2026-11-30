"""Compare frozen GLF-PA rasters to the reviewed raster on every non-support tile."""
import argparse
import csv
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
DATA = RUN.parents[1] / 'dataset'
OLD = RUN.parent / 'teacher'
COUNTS = ('tp', 'fp', 'fn', 'tn')
METRICS = ('iou','dice','precision','recall','coverage_bias_pp')
KS = (4, 8, 16)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def dump(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),encoding='utf-8')
    tmp.replace(path)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def row_range(row):
    start, _, _, height = map(int, re.search(r'_r(\d+)_c(\d+)_(\d+)x(\d+)$', row['id']).groups())
    return start, start + height


def audit(split,index,jobs):
    summary=[]
    for sp, by_k in split.items():
        all_ids={i for (s,i) in index if s==sp}
        origins=sorted(row_range(index[sp,i])[0] for i in all_ids)
        cutoff=origins[len(origins)//5]
        for k in KS:
            scope=by_k[str(k)]
            support,train,test,rem=(set(scope[n]) for n in ('support','train','test','remainder'))
            assert all(len(v)==len(set(v)) for v in scope.values()) and support.isdisjoint(test)
            job=jobs[sp,k]
            assert list(job['training'])==scope['support'] and list(job['dev'])==scope['test']
            assert len(support)==k and rem==all_ids-support and train<=rem-test and test<=rem
            test_plots={index[sp,i]['plot'] for i in test}
            n_plots=len({index[sp,i]['plot'] for i in all_ids})
            if n_plots==1:
                pool={i for i in all_ids if row_range(index[sp,i])[0]>cutoff+2048}
                assert max(row_range(index[sp,i])[0] for i in test)<=cutoff
                gap=min(row_range(index[sp,i])[0] for i in train|support)-max(row_range(index[sp,i])[1] for i in test)
                assert gap>=2048
            else:
                pool={i for i in all_ids if index[sp,i]['plot'] not in test_plots}
                gap=None
            assert support<=pool and train==pool-support and train
            assert {index[sp,i]['image_sha256'] for i in train|support}.isdisjoint(index[sp,i]['image_sha256'] for i in test)
            summary.append(dict(species=sp, K=k, n=len(all_ids), support=len(support), student_train=len(train),
                                test=len(test), remainder=len(rem), excluded_spatial=len(rem-train-test),
                                excluded_plots=sorted(test_plots), single_plot_min_edge_gap_px=gap))
    assert len(summary)==30
    for k,n in zip(KS,(1061,1021,941)):
        assert sum(r['remainder'] for r in summary if r['K']==k)==n
        assert sum(r['test'] for r in summary if r['K']==k)==116
    dump(HERE/'split_check.json', dict(split_sha256=sha((RUN/'划分/split.json').read_bytes()),species=summary))
    return summary


def read_mask(path, digest):
    data=path.read_bytes()
    assert sha(data)==digest,path
    with Image.open(io.BytesIO(data)) as im:
        assert im.mode=='L', (path,im.mode)
        a=np.asarray(im)
    positive=a==255
    assert int(positive.sum())==np.count_nonzero(a),path
    return positive


def measure(args):
    path, metadata, digest = args
    m=read_mask(path, digest)
    gt=read_mask(DATA/metadata['mask'], metadata['mask_sha256'])
    valid=read_mask(DATA/metadata['valid'], metadata['valid_sha256'])
    assert m.shape==gt.shape==valid.shape and not (m & ~valid).any()
    gt &= valid
    tp=int(np.count_nonzero(m & gt))
    n_gt=int(np.count_nonzero(gt))
    assert n_gt>0
    n_m=int(np.count_nonzero(m))
    total=int(np.count_nonzero(valid))
    return dict(tp=tp,fp=n_m-tp,fn=n_gt-tp,tn=total-n_gt-n_m+tp)


def metrics(c):
    t,f,n,b=(c[name] for name in COUNTS)
    return dict(iou=t/(t+f+n), dice=2*t/(2*t+f+n), precision=t/(t+f) if t+f else None,
                recall=t/(t+n), coverage_bias_pp=100*(f-n)/(t+f+n+b))


def score_one(sp,k,scope,index,job,historical_counts,workers):
    folder=RUN/'自动标注'/sp/f'K{k}'
    src=load(folder/'完成.json')
    assert src['teacher_arm']==job['arm'] and src['support']==scope['support']
    rem=scope['remainder']
    hashes=src['png_sha256']
    test=set(scope['test'])
    assert set(hashes)==set(rem) and set(src['development_equal'])==test
    assert {f.stem for f in folder.glob('*.png')}==set(rem)
    with ThreadPoolExecutor(workers) as pool:
        scores=list(pool.map(measure, ((folder/(i+'.png'),index[sp,i],hashes[i]) for i in rem)))
    images=[]; result=[]
    for i,c in zip(rem,scores):
        if i in test:
            assert c==historical_counts[sp,k,job['arm'],i], (sp,k,i,c)
        images.append(dict(species=sp,K=k,id=i,plot=index[sp,i]['plot'],fixed_dev=int(i in test),
                           **c,**metrics(c),pred_sha256=hashes[i]))
    for cohort, ids in (('remainder',set(rem)),('test',test)):
        items=[c for c in images if c['id'] in ids]
        sums={name:sum(c[name] for c in items) for name in COUNTS}
        result.append(dict(species=sp,K=k,cohort=cohort,n=len(items),**sums,**metrics(sums)))
    return images, result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    manifest=DATA/'manifest.csv'
    split=load(RUN/'划分/split.json')
    old=load(OLD/'plan.json')
    assert sha(manifest.read_bytes())==old['source_sha256']['dataset/manifest.csv']
    jobs={(j['species'],j['K']):j for j in old['jobs'] if j['primary']}
    index={(r['species'],r['id']):r for r in read_csv(manifest)}
    summary=audit(split,index,jobs)
    print('split verified',[(k,sum(c['student_train'] for c in summary if c['K']==k)) for k in KS],flush=True)
    if args.audit_only:return
    old_counts={(r['物种'],int(r['训练张数']),r['预测版本'],r['切片']):{n:int(r[n]) for n in COUNTS}
                for r in read_csv(OLD/'results/逐图像素计数.csv')}
    pending=list(jobs)
    image_rows=[]; results=[]
    while pending:
        before=len(pending)
        for sp,k in list(pending):
            if not (RUN/'自动标注'/sp/f'K{k}'/'完成.json').is_file():continue
            rr,ss=score_one(sp,k,split[sp][str(k)],index,jobs[sp,k],old_counts,args.workers)
            image_rows.extend(rr); results.extend(ss);pending.remove((sp,k));print(sp,k,ss[0]['iou'],flush=True)
        if len(pending)==before:
            if not args.wait:raise RuntimeError(f'Unfinished teacher packs: {pending}')
            time.sleep(10)
    assert len(image_rows)==3023 and len(results)==60
    save_csv(HERE/'direct_images.csv',image_rows)
    save_csv(HERE/'direct_scores.csv',results)
    macros=[]
    for k in KS:
        for cohort in ('remainder','test'):
            rr=[r for r in results if (r['K'],r['cohort'])==(k,cohort)]
            assert len(rr)==10 and all(r['precision'] is not None for r in rr)
            macros.append(dict(K=k,cohort=cohort,n=sum(r['n'] for r in rr),species=len(rr),
                               **{m:mean(r[m] for r in rr) for m in METRICS}))
    save_csv(HERE/'direct_macro.csv',macros)
    dump(HERE/'completion.json',dict(native_masks=len(image_rows),native_development_reproductions=sum(r['fixed_dev'] for r in image_rows),
                                     split_sha256=sha((RUN/'划分/split.json').read_bytes()),macro=macros))


if __name__=='__main__':main()
