"""Two parameter-free corrections of calibrated plant probabilities using the already observed tile views."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

def resize(a, size, mode):
    return cv2.resize(a, (size[1],size[0]),interpolation=mode)

@torch.inference_mode()
def refine(anchor_native, view_logits, features, windows, valid):
    anchor=np.asarray(anchor_native,dtype=np.float32)
    valid=np.asarray(valid,dtype=bool)
    assert valid.shape==anchor.shape and list(windows[0])==[0,anchor.shape[0],0,anchor.shape[1]]
    probabilities=torch.sigmoid(view_logits.detach().float()).reshape(-1,37,37).cpu().numpy()
    z=F.normalize(features.to(view_logits.device,dtype=torch.float32),dim=-1)
    assert len(probabilities)==len(z)==len(windows)
    den=np.zeros_like(anchor)
    d_projection=np.zeros_like(anchor)
    d_similarity=np.zeros_like(anchor)
    for j,(y0,y1,x0,x1) in enumerate(windows):
        sl=np.s_[y0:y1,x0:x1]
        m=valid[sl].astype(np.float32)
        fraction=resize(m,(37,37),cv2.INTER_AREA)
        observed=resize(anchor[sl]*m,(37,37),cv2.INTER_AREA)/np.maximum(fraction,1e-6)
        raw=probabilities[j]
        keep=fraction>.95
        if not keep.any():continue
        # The constant difference between view calibrations is unrelated to geometry.
        residual=(raw-observed)
        residual-=np.median(residual[keep])
        fine_shape=m.shape
        residual=np.clip(residual,-.4,.4)*keep
        ramp=lambda s:np.clip(1-np.abs(np.linspace(-1,1,s,dtype=np.float32)),.15,.75)/.75
        weights=np.ones_like(m) if j==0 else ramp(m.shape[0])[:,None]*ramp(m.shape[1])[None,:]
        d_projection[sl]+=weights*resize(residual,fine_shape,cv2.INTER_LINEAR)
        # Within each query view, only cells confidently classified in the same direction by the
        # native anchor and the view head can give neighbourhood votes. Both classes must be present.
        fg=np.flatnonzero(keep & (observed>=.8) & (raw>=.8))
        bg=np.flatnonzero(keep & (observed<=.2) & (raw<=.2))
        if min(len(fg),len(bg))>=3:
            similarities=[]
            for indices in [fg,bg]:
                dots=z[j] @ z[j][indices].T
                similarities.append(dots.topk(min(5,len(indices)),dim=1).values.mean(1))
            vote=((similarities[0]-similarities[1])/.06).sigmoid().reshape(37,37).cpu().numpy()
            change=(vote-observed)*keep
            d_similarity[sl]+=weights*resize(change,fine_shape,cv2.INTER_LINEAR)
        den[sl]+=weights
    ambiguous=4*anchor*(1-anchor)
    return {key:np.clip(anchor+ambiguous*scale*delta/np.maximum(den,1e-6),0,1).astype(np.float32)
            for key,scale,delta in [('reprojection',.8,d_projection),('agreement_memory',.35,d_similarity)]}

