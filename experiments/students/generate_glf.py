import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'teacher'
sys.path.insert(0,str(OLD))
from protocol import DATA,ENGINE,PLAN,data_index,read,sha,write
from run import native_mask,import_source

def run(gpu):
    torch.cuda.set_device(gpu);torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=False
    torch.backends.cudnn.benchmark=True
    plan=read(PLAN);idx=data_index()
    tgt=OUT/'自动标注'
    engine=import_source('glf_original_decoder',ENGINE)
    assert sha(ENGINE)==plan['source_sha256'][ENGINE.relative_to(OUT.parents[1]).as_posix()]
    split=read(OUT/'划分/split.json')
    for j,(sp,parts) in enumerate(split.items()):
        if j%2!=gpu:continue
        heads={};records={};paths={}
        for budget,part in parts.items():
            k=int(budget)
            job,=(v for v in plan['jobs'] if (v['species'],v['K'],v['primary'])==(sp,k,True))
            old=OLD/'模型与预测'/sp/f'K{k}'/job['arm']
            manifest=read(old/'predictions.json')
            assert sha(old/'head.pt')==manifest['checkpoint_sha256']
            assert manifest['training_ids']==part['support'] and manifest['dev_ids']==part['test']
            head,mean,std,cfg,info=engine.load_checkpoint(old/'head.pt')
            assert info['training_ids']==part['support'] and info['seed']==731 and cfg==engine.resolve_config(job['config'])
            heads[k]=(head,mean,std,cfg)
            paths[k]=old/'fixed'
            records[k]=dict(species=sp,K=k,teacher_sha256=manifest['checkpoint_sha256'],teacher_arm=job['arm'],
                            support=part['support'],png_sha256={},development_equal=[])
            (tgt/sp/f'K{k}').mkdir(parents=True,exist_ok=True)
        for i in parts['4']['remainder']:
            r=idx[i]
            cache=OLD/'冻结图像特征'/(i+'.pt')
            if not cache.exists():cache=OUT/'教师冻结特征'/(i+'.pt')
            feat=torch.load(cache,map_location='cpu',weights_only=False)
            assert feat['source_id']==i and feat['image_sha256']==r['image_sha256'] and not feat['labels_read']
            valid_file=DATA/r['valid']
            assert sha(valid_file)==r['valid_sha256']
            with Image.open(valid_file) as img:v=np.asarray(img.convert('L'))>0
            for k in (4,8,16):
                part=parts[str(k)]
                if i in part['support']:continue
                z=engine.predict(feat,*heads[k])
                whole,crops=[z[key].astype('float16').astype('float32') for key in ('whole','crops')]
                pred=native_mask(whole,crops,{'alpha':.5,'threshold':.5},v,256)
                if i in part['test']:
                    oldpath=paths[k]/(i+'.png')
                    with Image.open(oldpath) as img: diff=int((pred!=(np.asarray(img.convert('L'))>0)).sum())
                    assert diff==0,(sp,k,i,diff)
                    records[k]['development_equal'].append(i)
                dst=tgt/sp/f'K{k}'/(i+'.png');temp=dst.with_suffix('.tmp')
                Image.fromarray(pred.astype('uint8')*255).save(temp,format='PNG',compress_level=2)
                temp.replace(dst)
                records[k]['png_sha256'][i]=sha(dst)
        for k,r in records.items():
            assert set(r['png_sha256'])==set(parts[str(k)]['remainder'])
            assert set(r['development_equal'])==set(parts[str(k)]['test'])
            write(tgt/sp/f'K{k}'/'完成.json',r)
        print(sp,[(k,len(r['png_sha256'])) for k,r in records.items()],flush=True)

if __name__=='__main__':run(int(sys.argv[1]))
