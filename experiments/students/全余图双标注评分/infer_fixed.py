"""Apply archived K-only mainstream segmenters to every non-support image."""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import deeplabv3_resnet50

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OLD=ROOT/'baselines'
sys.path.insert(0,str(OLD))
import compare

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8388608),b''):
            h.update(block)
    return h.hexdigest()

def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)

@torch.inference_mode()
def run(device,method):
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cv2.setNumThreads(1)
    plan,idx=compare.load_plan()
    out=HERE/'固定模型预测'/method
    out.mkdir(parents=True,exist_ok=True)
    for sp,s in plan.items():
        species_images=[i for i,r in idx.items() if r['species']==sp]
        inputs={}
        for k in (4,8,16):
            folder=out/sp/f'K{k}'
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/'完成.json').is_file():
                continue
            old=OLD/method/sp/f'K{k}'
            support=s['训练集'][str(k)]
            dev=set(s['开发集'])
            ids=[i for i in species_images if i not in support]
            record=json.loads((old/'result.json').read_bytes())
            assert record['support']==support and set(record['dev'])==dev and record['seed']==731
            model=compare.UNet() if method=='UNet-R34' else deeplabv3_resnet50(weights=None,weights_backbone=None,num_classes=1)
            weight=old/'model.pt'
            model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
            model=model.cuda().to(memory_format=torch.channels_last).eval()
            def predict(i):
                if i not in inputs:
                    inputs[i]=compare.cm_input(idx[i])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=model(inputs[i][None].contiguous(memory_format=torch.channels_last))
                    if not isinstance(z,torch.Tensor):z=z['out']
                    p=z[0,0].float().sigmoid().cpu().numpy()
                return compare.output(p,idx[i])[0]
            proof=s['开发集'][0]
            diff=int((predict(proof)!=(np.asarray(Image.open(old/(proof+'.png')))>0)).sum())
            assert diff==0,(method,sp,k,proof,diff)
            for i in ids:
                name=i+'.png'
                if i in dev:
                    shutil.copyfile(old/name,folder/name)
                else:
                    Image.fromarray(predict(i).astype('uint8')*255).save(folder/name)
            write(folder/'完成.json',dict(method=method,species=sp,K=k,support=support,ids=ids,
                   checkpoint_sha256=sha(weight),reused=len(dev),inferred=len(ids)-len(dev),
                   reproduction_id=proof,reproduction_difference=diff))
            print(method,sp,k,len(ids),flush=True)
            del model

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
