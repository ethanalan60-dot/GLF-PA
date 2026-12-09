"""Fixed fourteen-view decoder. Whole+4 original views, 9 fine views, label access limited to support-f."""
import cv2,numpy as np,torch
import torch.nn.functional as F
from boundary_transfer import feature_views,read_head,reconstruct
from support_boundary import edge_share,blend
from refine import refine

def prepare_fine_bundle(coarse,extra):
    assert coarse['image_sha256']==extra['image_sha'] and coarse['weights_sha256']==extra['weights']
    assert len(coarse['windows'])==5 and len(extra['windows'])==9
    return dict(coarse,features=torch.cat([coarse['features'][:1],extra['features']]),windows=[coarse['windows'][0],*extra['windows']])

def features_for_heads(net,rgb,fine,models):
    high={key:[] for key in models}
    for z in feature_views(net,rgb,fine['features'],fine['windows']):
        for key,model in models.items():high[key].append(read_head(z,model))
    return high

def aligned(bundle,raw):
    h,w=bundle['size'];acc=torch.zeros((h//4,w//4),device=raw.device);weights=torch.zeros_like(acc)
    for j,(y0,y1,x0,x1) in enumerate(bundle['windows']):
        ya,yb,xa,xb=y0//4,y1//4,x0//4,x1//4
        p=F.interpolate(raw[j:j+1].float().sigmoid(),(yb-ya,xb-xa),mode='bilinear',align_corners=False)[0,0]
        def taper(n):return (1-(2*torch.linspace(0,1,n,device=p.device)-1).abs()).clamp(.15,.75)/.75
        alpha=.72 if j==0 else taper(yb-ya)[:,None]*taper(xb-xa)[None,:]
        acc[ya:yb,xa:xb]+=alpha*p;weights[ya:yb,xa:xb]+=alpha
    assert (weights>0).all()
    return cv2.resize((acc/weights).cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR)

def scores(reader,coarse,fine,model,hi_probs,valid,share):
    """reader implements Historical.logits, engine.predict. Return native float scores prior to .5 cutoff."""
    lc=reader.logits(coarse,model);lf=reader.logits(fine,model)
    pair=reader.engine.predict(fine,*model);pg=pair['whole'];pl=pair['crops']
    pc=aligned(coarse,lc);pn=refine(pc,lc,coarse['features'],coarse['windows'],valid)['agreement_memory']
    a=reconstruct(pl,hi_probs,lf,fine['windows'],valid);pe=a['boundary_transfer']
    return dict(combined=blend(pn,pe,share),equal14=(pc+pl)*.5,full_fine=(pg+pl)*.5,scale_only=blend(pc,pl,share),coarse_only=blend(pn,pl,share),boundary_only=blend(pc,pe,share),aligned=pc,near_aligned=pn,fine=pl,fine_boundary=pe,fine_direct_anyup=a['anyup_direct'],whole=pg)
