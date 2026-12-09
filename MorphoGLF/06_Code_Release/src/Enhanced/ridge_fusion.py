"""Complementary coverage regression and semantic predictions on the same frozen DINOv3 inputs."""
import numpy as np,torch
import torch.nn.functional as F

@torch.inference_mode()
def ridge_probability(state,bundle):
    cuda=bundle['features'].to('cuda');z=cuda.index_select(-1,state['channels'].cuda()).float()
    coef=(state['coef']/state['std']).cuda();bias=state['intercept']-(state['mean']*state['coef']/state['std']).sum()
    token=(z@coef+bias.cuda()).clamp(0,1).reshape(-1,1,37,37)
    h,w=bundle['size'];a=np.zeros((h,w),np.float32);den=np.zeros_like(a)
    for j,(y0,y1,x0,x1) in enumerate(bundle['windows']):
        d=y1-y0;e=x1-x0;s=np.s_[y0:y1,x0:x1]
        p=F.interpolate(token[j:j+1],(d,e),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
        if j==0:whole=p
        else:
            wt=(np.maximum(np.hanning(d),.05)[:,None]*np.maximum(np.hanning(e),.05)[None,:]).astype(np.float32)
            a[s]+=p*wt;den[s]+=wt
    local=np.divide(a,den,out=whole.copy(),where=den>0)
    return (whole+local)*.5

def combine(near,ridge):
    """First matched equal-weight average. Then an area-fraction head's endpoint confidence weighs its correction.

    The conditional variant keeps at least one-half of the semantic estimate; a predicted 50% occupancy
    is uninformative about point membership, while a ridge estimate near 0/1 can correct a confident semantic error.
    Both implementations use only the two heads trained on exactly the same K masks.
    """
    average=(near+ridge)*.5
    strength=np.abs(2*ridge-1)*.5
    return dict(mean=average,fraction_confidence=near+strength*(ridge-near))
