"""Matched controls for the appearance correction: view coverage and agreement of exemplar labels."""
import cv2,numpy as np,torch
import torch.nn.functional as F
@torch.inference_mode()
def ablate(anchor,logits,features,windows,valid):
    p=logits.float().sigmoid().reshape(-1,37,37).cpu().numpy()
    z=F.normalize(features.to(logits.device,dtype=torch.float32),dim=-1)
    den=np.zeros_like(anchor);outputs={k:np.zeros_like(anchor) for k in ('whole_raw','whole_agree','multi_raw','multi_agree','coordinate_vote')}
    for j,(y0,y1,x0,x1) in enumerate(windows):
        sl=np.s_[y0:y1,x0:x1];hh,ww=y1-y0,x1-x0
        v=valid[sl].astype('float32');frac=cv2.resize(v,(37,37),interpolation=cv2.INTER_AREA)
        observed=cv2.resize(anchor[sl]*v,(37,37),interpolation=cv2.INTER_AREA)/np.maximum(frac,1e-6);keep=frac>.95
        if not keep.any():continue
        taper=lambda n:np.clip(1-np.abs(np.linspace(-1,1,n,dtype=np.float32)),.15,.75)/.75
        weights=np.ones_like(v) if j==0 else taper(hh)[:,None]*taper(ww)[None,:]
        den[sl]+=weights
        for rule in ['raw','agree']:
            fg=(p[j]>=.8)&keep;bg=(p[j]<=.2)&keep
            if rule=='agree':
                fg &= observed>=.8;bg &= observed<=.2
            f=np.flatnonzero(fg);b=np.flatnonzero(bg)
            if min(len(f),len(b))<3:continue
            av=[(z[j]@z[j][t].T).topk(min(5,len(t)),dim=1).values.mean(1) for t in (f,b)]
            vote=((av[0]-av[1])/.06).sigmoid().reshape(37,37).cpu().numpy()
            dev=cv2.resize((vote-observed)*keep,(ww,hh),interpolation=cv2.INTER_LINEAR)
            outputs['multi_'+rule][sl]+=weights*dev
            if j==0:outputs['whole_'+rule][sl]+=dev
            if rule=='agree':
                df=cv2.distanceTransform((~fg).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                db=cv2.distanceTransform((~bg).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
                # A spatial-only comparator uses a soft nearest-class vote in units of one token.
                vote=1/(1+np.exp(np.clip(df-db,-60,60)))
                dev=cv2.resize((vote-observed)*keep,(ww,hh),interpolation=cv2.INTER_LINEAR)
                outputs['coordinate_vote'][sl]+=weights*dev
    return {k:np.clip(anchor+4*anchor*(1-anchor)*.35*d/(1 if k.startswith('whole_') else np.maximum(den,1e-6)),0,1) for k,d in outputs.items()}

