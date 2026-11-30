"""Train matched U-Net students with dispersed or clustered supervision errors."""
import argparse, csv, json, sys
from pathlib import Path
import cv2
import numpy as np
import torch
from error_geometry import targets
ROOT = Path(__file__).resolve().parent
STUDENTS = ROOT.parent/"students"
sys.path.insert(0,str(STUDENTS/"training"))
import paired

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species",choices=("狐尾藻","飞机草","刺萼龙葵","加拿大一枝黄花"))
    parser.add_argument("--gpu",type=int,default=0)
    a=parser.parse_args()
    torch.cuda.set_device(a.gpu)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cv2.setNumThreads(1)
    split_file=STUDENTS/"划分/split.json"
    part=json.loads(split_file.read_bytes())[a.species]["16"]
    with (paired.DATA/"manifest.csv").open(encoding="utf-8-sig") as f:
        index={r["id"]:r for r in csv.DictReader(f)}
    output=ROOT/"outputs"/a.species
    grids={"B":{},"C":{}}
    for i in part["train"]:
        row=index[i]
        _,_,boundary,cluster=targets(i,paired.binmask(paired.DATA/row["mask"]),
            paired.binmask(STUDENTS/"自动标注"/a.species/"K16"/(i+".png")),
            paired.binmask(paired.DATA/row["valid"]))
        for name,grid in (("B",boundary),("C",cluster)):
            file=output/"targets"/name/(i+".npy")
            file.parent.mkdir(exist_ok=True,parents=True)
            np.save(file,grid,allow_pickle=False)
            grids[name][i]=file
    cache={}
    for seed in paired.SEEDS:
        for name,labels in grids.items():
            directory=output/name/str(seed)
            if not (directory/"result.json").is_file():
                paired.train(a.gpu,"UNet-R34",a.species,16,seed,name,part,index,cache,
                    directory,output/"progress.json",paired.sha(split_file),grid_targets=labels)

if __name__=="__main__":main()
