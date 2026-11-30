import argparse
import json
import os
import sys
from pathlib import Path

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'teacher'
sys.path.insert(0,str(OLD))
from protocol import ENCODER,DATA,data_index
from run import import_source

def main(shard):
    os.environ['CUDA_VISIBLE_DEVICES']=str(shard)
    import torch
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    encoder=import_source('original_glf_encoder',ENCODER)
    model=encoder.encoder('cuda')
    split=json.loads((OUT/'划分/split.json').read_bytes())
    idx=data_index()
    cache=OUT/'教师冻结特征'
    cache.mkdir(exist_ok=True)
    for j,(sp,c) in enumerate(split.items()):
        if j%2!=shard:continue
        num=0
        for i in c['4']['remainder']:
            if (OLD/'冻结图像特征'/(i+'.pt')).is_file():continue
            r=idx[i]
            encoder.build_or_read_cache(dict(id=i,image=str(DATA/r['image']),image_sha256=r['image_sha256']),model,cache)
            num+=1
        print(sp,num,flush=True)

if __name__=='__main__':main(int(sys.argv[1]))
