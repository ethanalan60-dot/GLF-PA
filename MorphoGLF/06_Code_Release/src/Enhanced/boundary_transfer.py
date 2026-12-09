"""Image-guided upsampling comparator and cell-wise redistribution of its boundary correction."""
from pathlib import Path
import sys
import cv2,numpy as np,torch
import torch.nn.functional as F
HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE/'upstream_anyup'))
from anyup.model import AnyUp

def load_upsampler(device='cuda'):
    net=AnyUp().eval().to(device)
    path=HERE/'upstream_anyup/anyup_multi_backbone.pth'
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net

@torch.inference_mode()
def feature_views(net,rgb,features,windows):
    dev=next(net.parameters()).device
    for j,(y0,y1,x0,x1) in enumerate(windows):
        r=np.array(rgb[y0:y1,x0:x1],copy=True)
        im=torch.from_numpy(r).to(dev,dtype=torch.float32).permute(2,0,1)[None]/255
        im=F.interpolate(im,(296,296),mode='bicubic',align_corners=False,antialias=True)
        im=(im-im.new_tensor([.485,.456,.406]).view(1,3,1,1))/im.new_tensor([.229,.224,.225]).view(1,3,1,1)
        low=features[j].to(dev,dtype=torch.float32).T.reshape(1,-1,37,37)
        yield net(im,low,output_size=(148,148),q_chunk_size=512)

@torch.inference_mode()
def read_head(high,model):
    head,mean,std,cfg=model
    feat=((high-mean.reshape(1,-1,1,1))/std.reshape(1,-1,1,1)).clamp(-10,10)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cfg['amp']):
        pred=head(feat.contiguous(memory_format=torch.channels_last))
    return pred.float().sigmoid().squeeze().cpu().numpy()

def reconstruct(anchor,hi_probs,low_logits,windows,valid):
    """High maps from a matched readout, one 148-square native-probability grid per view."""
    original=np.asarray(anchor,np.float32)
    den=np.zeros_like(original);direct=np.zeros_like(original);resid=np.zeros_like(original)
    low=low_logits.detach().float().sigmoid().cpu().numpy().reshape(-1,37,37)
    for j,(y0,y1,x0,x1) in enumerate(windows):
        hi=hi_probs[j]
        ref=cv2.resize(low[j],(148,148),interpolation=cv2.INTER_LINEAR)
        delta=hi-ref
        # Remove the average displacement of each native 4-by-4 subcell block. This isolates
        # boundary relocation from a shift in the local foreground prior. Thresholded areas can change.
        delta-=np.repeat(np.repeat(delta.reshape(37,4,37,4).mean((1,3)),4,0),4,1)
        h,w=y1-y0,x1-x0;s=np.s_[y0:y1,x0:x1]
        taper=lambda n:np.clip(1-np.abs(np.linspace(-1,1,n,dtype=np.float32)),.15,.75)/.75
        weights=np.ones((h,w),np.float32)*.72 if j==0 else taper(h)[:,None]*taper(w)[None,:]
        direct[s]+=weights*cv2.resize(hi,(w,h),interpolation=cv2.INTER_LINEAR)
        resid[s]+=weights*cv2.resize(delta,(w,h),interpolation=cv2.INTER_LINEAR)
        den[s]+=weights
    return {'anyup_direct':direct/den,'boundary_transfer':np.clip(original+resid/den,0,1)}

