"""Reproduce the separately archived K4 fine-view encoder path in a fresh CUDA process."""
import argparse
import os
from pathlib import Path
import sys

p=argparse.ArgumentParser()
p.add_argument('image',type=Path)
p.add_argument('size',type=int)
p.add_argument('output',type=Path)
p.add_argument('gpu')
a=p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
import numpy as np
import torch
from PIL import Image
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.backends.cudnn.benchmark=True
import dinov3_encoder as enc
net=enc.encoder('cuda')
with Image.open(a.image) as im:
    rgb=np.asarray(im.convert('RGB'))
assert rgb.shape[:2]==(1024,1024)
off=[0,(1024-a.size)//2,1024-a.size]
windows=[(y,y+a.size,x,x+a.size) for y in off for x in off]
z=torch.stack([enc.features(net,rgb[y:y1,x:x1]).cpu().half() for y,y1,x,x1 in windows])
torch.save(dict(features=z,windows=windows,peak=torch.cuda.max_memory_allocated()),a.output)
