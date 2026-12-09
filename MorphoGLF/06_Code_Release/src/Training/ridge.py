import numpy as np
import torch
from PIL import Image
import decoder_engine
from runtime import sha
PERM=np.random.default_rng(61201).permutation(1024)

def load_binary(row,key):
    assert sha(row[key])==row[key+"_sha256"]
    with Image.open(row[key]) as im:
        return np.asarray(im.convert("L"))!=0

@torch.inference_mode()
def fit_ridge(train_ids,index,cache_path,regularizer=0.1):
    engine=decoder_engine
    gram=torch.zeros((1024,1024),device="cuda",dtype=torch.float64)
    sx=torch.zeros(1024,device="cuda",dtype=torch.float64)
    sy=torch.zeros((),device="cuda",dtype=torch.float64)
    xy=torch.zeros_like(sx)
    n=0
    for ident in train_ids:
        row=index[ident]
        b=torch.load(cache_path(ident),map_location="cpu",weights_only=True)
        assert b["source_id"]==ident and b["image_sha256"]==row["image_sha256"]
        mask,valid=load_binary(row,"mask"),load_binary(row,"valid")
        y,keep,_=engine.targets_for_windows(mask.astype(np.uint8),valid,b["windows"],size=37,mode="soft")
        keep=keep.flatten().cuda()
        y=y.flatten().cuda()[keep].double()
        x=b["features"].cuda().reshape(-1,1024)[keep].double()
        gram.addmm_(x.T,x)
        sx+=x.sum(0)
        sy+=y.sum()
        xy+=x.T@y
        n+=len(y)
    mean,my=sx/n,sy/n
    cov=gram/n-torch.outer(mean,mean)
    std=cov.diag().clamp(min=1e-12).sqrt()
    cov=cov/std[:,None]/std[None,:]
    d=(xy/n-mean*my)/std
    ids=torch.from_numpy(PERM).cuda()
    h=cov.index_select(0,ids).index_select(1,ids)
    h.diagonal().add_(regularizer)
    beta=torch.linalg.solve(h,d[ids])
    assert torch.isfinite(beta).all()
    return dict(channels=ids.cpu(),mean=mean[ids].float().cpu(),std=std[ids].float().cpu(),
                coef=beta.float().cpu(),intercept=my.float().cpu(),n=n,dimension=len(beta))
