from pathlib import Path
import os,sys,time,json,argparse
os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['OPENBLAS_NUM_THREADS']='1'
here=Path(__file__).parent.resolve();root=here.parents[1];old=root/'十物种自主研发_20261201'
sys.path[:0]=[str(old/'round1'),str(here.parent/'02_methods')]
from historical import Historical,DATA,REVIEW,read,sha,pil,csvrows,write
from refine import refine
from support_boundary import edge_share,blend
from unified_fine import prepare_fine_bundle,features_for_heads,aligned
from shared_readout import mean_deviation
from boundary_transfer import load_upsampler,reconstruct
from ridge_fusion import ridge_probability
from linear_consensus import scores
import numpy as np,torch,cv2
from PIL import Image
def main(shard,shards):
    r=Historical();net=load_upsampler();ref=here/'round2';dest=here/'linear_native';dest.mkdir(exist_ok=True)
    spec=read(here/'five_draw_plan.json')['tasks'];rs={(j['species'],int(j['K']),int(j['draw'])):j for j in csvrows(here/'ridge_draw/sources.csv')}
    archive={ (j['species'],j['K']):j for j in read(old/'feature_probe/late_extension/prediction_manifest.json')['jobs']}
    primary={(j['species'],j['K']):j for j in r.plan['jobs'] if j['primary']};spp=list(dict.fromkeys(t['species'] for t in spec))
    for sp in spp[shard::shards]:
        models={};ridges={};shares={};cache={}
        subset=[t for t in spec if t['species']==sp]+[dict(species=sp,K=k,salt=-1,seed=731,ids=primary[sp,k]['training'],dev=primary[sp,k]['dev']) for k in (4,8,16)]
        for t in subset:
            k,d,seed=t['K'],t['salt'],t['seed'];key=(k,d,seed)
            if d==-1:
                model,cp=r.head(primary[sp,k],seed);rp=Path(archive[sp,k]['complete']).parent/'heads.pt'
            else:
                rec=read(here/'five_draw'/sp/f'K{k}'/f'draw{d}'/f's{seed}'/'result.json');cp=Path(rec['model']);assert sha(cp)==rec['model_sha256']
                h,m,s,cfg,info=r.engine.load_checkpoint(cp);assert info['training_ids']==t['ids'];model=(h,m,s,cfg);rp=Path(rs[sp,k,d]['checkpoint'])
            models[key]=model
            if (k,d) not in shares:
                state=torch.load(rp,map_location='cpu',weights_only=False);ridges[k,d]=state['heads']['late'] if d==-1 else state
                for i in t['ids']:
                    if i not in cache:cache[i]=(pil(DATA/r.idx[i]['mask'],'L')>0,pil(DATA/r.idx[i]['valid'],'L')>0)
                shares[k,d]=edge_share([cache[i] for i in t['ids']])
        del cache
        for i in subset[0]['dev']:
            dst=dest/sp/i;out=dst/'complete.json'
            if out.is_file():continue
            dst.mkdir(parents=True,exist_ok=True);start=time.perf_counter();row=r.idx[i];b=r.bundle(i);rgb=pil(DATA/row['image'],'RGB');valid=pil(DATA/row['valid'],'L')>0
            e=torch.load(REVIEW/'双尺度视野/extra_features/384'/(i+'.pt'),map_location='cpu',weights_only=False);bf=prepare_fine_bundle(b,e);guide=r.scope['Guide'](DATA/row['image'],valid)
            pending={key:m for key,m in models.items() if not (dst/f'K{key[0]}_d{key[1]}_s{key[2]}.npz').exists()}
            high=features_for_heads(net,rgb,bf,pending) if pending else {}
            for (k,d),state in ridges.items():
                target=dst/f'K{k}_d{d}_ridge.npy'
                if target.is_file():continue
                tf=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=False
                p=ridge_probability(state,b);torch.backends.cuda.matmul.allow_tf32=tf
                tempora=target.with_name(target.stem+'.partial.npy');np.save(tempora,p);tempora.replace(target)
            for key,model in pending.items():
                k,d,seed=key;lc=r.logits(b,model);lf=r.logits(bf,model)
                fp=r.engine.predict(bf,*model)['crops'];coarse=aligned(b,lc)
                simple=(coarse+fp)*.5
                ed=reconstruct(fp,high[key],lf,bf['windows'],valid)['boundary_transfer']
                raw=(coarse+aligned(bf,lf))*.5 if k==4 else mean_deviation(b,lc)
                base=guide.refine(raw,18);n=refine(base,lc,b['features'],b['windows'],valid)['agreement_memory']
                n=n*.55/np.maximum(n*.55+(1-n)*.45,1e-8);spatial=blend(n,ed,shares[k,d]);p=dst/f'K{k}_d{d}_s{seed}.npz'
                tmp=p.with_name(p.stem+'.partial.npz');np.savez(tmp,simple=simple,spatial=spatial);tmp.replace(p)
            write(out,dict(models={f'{k}/{d}/{s}':m[3]['architecture'] for (k,d,s),m in models.items()},full_precision='float32',id=i,valid_sha256=row['valid_sha256'],seconds=time.perf_counter()-start,source=sha(Path(__file__)),protocol=sha(here/'linear_plan.json')))
            print(sp,i,round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--shard',type=int,required=True);a.add_argument('--shards',type=int,required=True);v=a.parse_args();main(v.shard,v.shards)
