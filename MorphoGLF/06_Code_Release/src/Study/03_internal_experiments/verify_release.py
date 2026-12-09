from pathlib import Path
import sys,time,json,hashlib,csv
here=Path(__file__).parent.resolve();root=here.parents[1];old=root/'十物种自主研发_20261201'
sys.path[:0]=[str(old/'round1'),str(here.parent/'02_methods')]
from historical import DATA,REVIEW,read,pil,write
from protocol import data_index,PLAN
import torch,numpy as np,cv2,pandas as pd
from PIL import Image
cv2.setNumThreads(1)
def sha(p):
    digest=hashlib.sha256()
    with Path(p).open('rb') as fp:
        for chunk in iter(lambda:fp.read(2**20),b''):digest.update(chunk)
    return digest.hexdigest()
def count(m,y):
    tp=int(np.count_nonzero(m&y));return [tp,int(np.count_nonzero(m))-tp,int(np.count_nonzero(y))-tp]
def main():
    idx=data_index();jobs=[j for j in read(PLAN)['jobs'] if j['primary']];spnames={j['species'] for j in jobs}
    pri={(j['species'],j['K']):j for j in jobs};dest=here/'release';dest.mkdir(exist_ok=True)
    spec=read(here/'five_draw_plan.json')['tasks'];bench=read(old/'feature_probe/late_extension/prediction_manifest.json')['jobs']
    a={(j['species'],j['K']):Path(j['complete']).parent/'heads.pt' for j in bench}
    rr={(j['species'],int(j['K']),int(j['draw'])):j for j in pd.read_csv(here/'ridge_draw/sources.csv').to_dict('records')}
    models={}
    for t in spec:
        sp,k,d,s=t['species'],t['K'],t['salt'],t['seed'];z=read(here/'five_draw'/sp/f'K{k}'/f'draw{d}'/f's{s}'/'result.json');rp=rr[sp,k,d]
        models[sp,k,d,s]=dict(head_path=z['model'],head_sha=z['model_sha256'],ridge_path=rp['checkpoint'],ridge_sha=rp['sha'],support_ids='|'.join(t['ids']))
    for j in jobs:
        sp,k=j['species'],j['K'];z=read(here/'round1'/sp/f'K{k}/s731/result.json');rp=a[sp,k]
        models[sp,k,-1,731]=dict(head_path=z['head'],head_sha=z['head_sha256'],ridge_path=str(rp),ridge_sha=sha(rp),support_ids='|'.join(j['training']))
    assert len(models)==480
    pd.DataFrame([dict(species=k[0],K=k[1],draw=k[2],seed=k[3],**v) for k,v in models.items()]).to_csv(dest/'model_index.csv',index=False)
    while True:
        done=0;progress=0
        for manifest in (here/'linear_native').glob('*/*/complete.json'):
            sp=manifest.parents[1].name;i=manifest.parent.name;folder=dest/sp/i;out=folder/'verified.json';fixed=here/'linear_fixed_scores'/sp/i/'result.json'
            if out.is_file():done+=1;continue
            if not fixed.is_file():continue
            folder.mkdir(parents=True,exist_ok=True);base=manifest.parent;meta=read(manifest);rec=read(fixed)['rows'];expected={(j['K'],j['draw'],j['seed'],j['endpoint']):[j['tp'],j['fp'],j['fn']] for j in rec if j['arm']=='spatial_conditional'}
            assert len(expected)==96
            data=idx[i];valid=pil(DATA/data['valid'],'L')>0;y=(pil(DATA/data['mask'],'L')>0)&valid;rows=[]
            source_rgb_sha=data['image_sha256'];ridge={}
            for key,arch in meta['models'].items():
                k,d,s=map(int,key.split('/'));state=models[sp,k,d,s];pr=base/f'K{k}_d{d}_s{s}.npz';rr=base/f'K{k}_d{d}_ridge.npy'
                if (k,d) not in ridge:
                    arr=np.load(rr);assert arr.dtype==np.float32 and arr.shape==valid.shape and np.isfinite(arr).all() and (arr>=0).all() and (arr<=1).all()
                    ridge[k,d]=arr,sha(rr)
                qr,rsha=ridge[k,d]
                with np.load(pr) as handle:
                    simple=handle['simple'];spatial=handle['spatial']
                for p in (simple,spatial):assert p.dtype==np.float32 and p.shape==valid.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
                score=(spatial+qr)*.5 if arch=='linear' else spatial
                m=(score>=.5)&valid;n,labels,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=4);keep=st[:,-1]>=256;keep[0]=False
                assert count(m,y)==expected[k,d,s,'native'] and count(keep[labels],y)==expected[k,d,s,'filtered']
                png=folder/f'K{k}_d{d}_s{s}.png';Image.fromarray(m).save(png,compress_level=1)
                with Image.open(png) as im:assert np.array_equal(np.array(im).astype(bool),m)
                rows.append(dict(species=sp,id=i,K=k,draw=d,seed=s,architecture=arch,rgb_sha=source_rgb_sha,valid_sha=data['valid_sha256'],head_sha=state['head_sha'],ridge_model_sha=state['ridge_sha'],probability_path=str(pr),probability_sha=sha(pr),ridge_probability_path=str(rr),ridge_probability_sha=rsha,mask_path=str(png),mask_sha=sha(png)))
            assert len(rows)==48;write(out,dict(rows=rows,protocol=sha(here/'linear_plan.json'),rule_source=sha(here.parent/'02_methods/linear_consensus.py'),two_native_counts_exact=True))
            done+=1;progress+=1;print(sp,i,flush=True)
        if done==116:break
        if not progress:time.sleep(5)
    results=[r for p in dest.glob('*/*/verified.json') for r in read(p)['rows']];df=pd.DataFrame(results)
    assert len(df)==5568 and df.id.nunique()==116 and df.species.nunique()==10
    df.to_csv(dest/'prediction_index.csv.gz',index=False)
    write(dest/'completion.json',dict(models=480,random_comparison_contexts=450,original_contexts=30,per_tile_predictions=len(df),tiles=116,genuine_new_shared_heads=180,reused_shared_heads=270,readout='spatial_conditional; original 5-view-fit and 14-input inference',selected=.5,verified='Every saved mask decoded and checked pixelwise against float32 reconstruction. Both raw native and previous component-filtered count triplets reproduce the study table for every query.',model_index_sha=sha(dest/'model_index.csv'),prediction_index_sha=sha(dest/'prediction_index.csv.gz'),source=sha(Path(__file__))))
if __name__=='__main__':main()
