from pathlib import Path
import os,sys,time,json
os.environ['CUDA_VISIBLE_DEVICES']='0';os.environ['OPENBLAS_NUM_THREADS']='1'
here=Path(__file__).parent.resolve();root=here.parents[1];old=root/'十物种自主研发_20261201'
sys.path[:0]=[str(old/'round1'),str(here.parent/'02_methods')]
from historical import Historical,DATA,REVIEW,read,sha,pil,write
from protocol import ENCODER
from run import import_source
from unified_fine import prepare_fine_bundle,features_for_heads,aligned
from shared_readout import mean_deviation,guide_probability
from refine import refine
from support_boundary import edge_share,blend
from ridge_fusion import ridge_probability
from boundary_transfer import load_upsampler,reconstruct
import numpy as np,torch,cv2,pandas as pd
def main():
    r=Historical();net=load_upsampler();encoder=import_source('cost_dino',ENCODER);frozen=encoder.encoder('cuda')
    jobs=[j for j in r.plan['jobs'] if j['primary'] and j['species']=='狐尾藻'];arc={(j['species'],j['K']):j for j in read(old/'feature_probe/late_extension/prediction_manifest.json')['jobs']}
    out=here/'resources';rows=[]
    for j in jobs:
        k=j['K'];sp=j['species'];model,cp=r.head(j,731);arch=model[3]['architecture'];rp=Path(arc[sp,k]['complete']).parent/'heads.pt';st=torch.load(rp,map_location='cpu',weights_only=False)['heads']['late']
        frac=edge_share([(pil(DATA/r.idx[i]['mask'],'L')>0,pil(DATA/r.idx[i]['valid'],'L')>0) for i in j['training']])
        for arg,i in enumerate([j['dev'][0]]+j['dev'][:3]):
            row=r.idx[i];rgb=pil(DATA/row['image'],'RGB');valid=pil(DATA/row['valid'],'L')>0
            b0=r.bundle(i);e0=torch.load(REVIEW/'双尺度视野/extra_features/384'/(i+'.pt'),map_location='cpu',weights_only=False);wins=b0['windows']+list(e0['windows']) if isinstance(b0['windows'],list) else list(b0['windows'])+list(e0['windows'])
            for mode in ('simple_conditional','spatial_conditional'):
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                z=torch.stack([encoder.features(frozen,rgb[y:y1,x:x1]).cpu().half() for y,y1,x,x1 in wins]);b=dict(b0,features=z[:5]);e=dict(e0,features=z[5:]);bf=prepare_fine_bundle(b,e)
                torch.cuda.synchronize();encode=time.perf_counter()-start;lc=r.logits(b,model);lf=r.logits(bf,model);coarse=aligned(b,lc);fp=r.engine.predict(bf,*model)['crops']
                if mode=='simple_conditional':p=(coarse+fp)*.5
                else:
                    hi=features_for_heads(net,rgb,bf,{0:model})[0];ed=reconstruct(fp,hi,lf,bf['windows'],valid)['boundary_transfer']
                    raw=(coarse+aligned(bf,lf))*.5 if k==4 else mean_deviation(b,lc)
                    near=refine(guide_probability(raw,rgb,valid),lc,b['features'],b['windows'],valid)['agreement_memory'];near=near*.55/np.maximum(near*.55+(1-near)*.45,1e-8);p=blend(near,ed,frac)
                if arch=='linear':
                    tf=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=False;q=ridge_probability(st,b);torch.backends.cuda.matmul.allow_tf32=tf;p=(p+q)*.5
                mask=(p>=.5)&valid;torch.cuda.synchronize();sec=time.perf_counter()-start
                if arg:rows.append(dict(K=k,architecture=arch,method=mode,id=i,total_seconds=sec,encode_seconds=encode,decode_seconds=sec-encode,peak_bytes=torch.cuda.max_memory_allocated(),foreground=int(mask.sum())))
        print(k,flush=True)
    pd.DataFrame(rows).to_csv(out/'final_runtime_raw.csv',index=False)
    summary=pd.DataFrame(rows).groupby(['K','architecture','method'])[['total_seconds','encode_seconds','decode_seconds','peak_bytes']].median()
    summary['peak_GiB']=summary.peak_bytes/2**30;summary.to_csv(out/'final_runtime.csv')
    write(out/'final_runtime_protocol.json',dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,images=jobs[0]['dev'][:3],warmup_per_method_per_head=1,measured_per_method_per_head=3,timing='Single model; full native RGB from RAM, 14 sequential RGB views, original DINOv3, default host feature buffers, predicted native valid binary mask; CUDA synchronized, without file encoding. Frozen DINO/AnyUp resident for both arms. Other real jobs concurrently occupied GPU; these values are workload-dependent.',source=sha(Path(__file__))))
if __name__=='__main__':main()
