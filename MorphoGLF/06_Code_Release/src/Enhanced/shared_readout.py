"""Portable modal historical readout, frozen across crops and datasets. No query labels."""
import cv2,numpy as np,torch
import torch.nn.functional as F
from unified_fine import aligned
from refine import refine
from support_boundary import blend

def mean_deviation(bundle,raw):
    h,w=bundle['size'];acc=torch.zeros((h//4,w//4),device=raw.device);sq=torch.zeros_like(acc);den=torch.zeros_like(acc)
    for n,(y0,y1,x0,x1) in enumerate(bundle['windows']):
        ya,yb,xa,xb=y0//4,y1//4,x0//4,x1//4
        a=F.interpolate(raw[n:n+1].float().sigmoid(),(yb-ya,xb-xa),mode='bilinear',align_corners=False)[0,0]
        def taper(d):return (1-(2*torch.linspace(0,1,d,device=a.device)-1).abs()).clamp(.15,.75)/.75
        c=.72 if n==0 else taper(yb-ya)[:,None]*taper(xb-xa)[None,:]
        s=np.s_[ya:yb,xa:xb];acc[s]+=c*a;sq[s]+=c*(a*a);den[s]+=c
    mu=acc/den;std=(sq/den-mu*mu).clamp_min(0).sqrt();output=(mu+.35*std).clamp(0,1)
    return cv2.resize(output.cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR)

def guide_probability(p,rgb,valid):
    h,w=valid.shape;r=max(1,round(18*np.sqrt(h*w)/1024))
    red,green,blue=(np.asarray(rgb,np.float32)/255).transpose(2,0,1)
    x=.299*red+.587*green+.114*blue;y=green-.5*(red+blue);v=np.asarray(valid,np.float32)
    def box(a):return cv2.boxFilter(a,-1,(2*r+1,2*r+1),normalize=True,borderType=cv2.BORDER_REFLECT_101)
    inv=1/np.maximum(box(v),1e-6)
    def avg(a):return box(a*v)*inv
    mx,my=avg(x),avg(y)
    a=np.maximum(0,avg(x*x)-mx*mx)+.001;b=avg(x*y)-mx*my;d=np.maximum(0,avg(y*y)-my*my)+.001
    det=np.maximum(a*d-b*b,1e-12);ia,ib,id_=d/det,-b/det,a/det
    mp=avg(p);xp=avg(x*p)-mx*mp;yp=avg(y*p)-my*mp
    ax=ia*xp+ib*yp;ay=ib*xp+id_*yp;bias=mp-ax*mx-ay*my
    return np.clip(avg(ax)*x+avg(ay)*y+avg(bias),0,1)

def shared_scores(coarse,fine,lc,lf,rgb,valid,K,share,fine_plain,fine_edge):
    raw=(aligned(coarse,lc)+aligned(fine,lf))*.5 if K==4 else mean_deviation(coarse,lc)
    anchor=guide_probability(raw,rgb,valid);near=refine(anchor,lc,coarse['features'],coarse['windows'],valid)['agreement_memory']
    def center(p):return p*.55/np.maximum(p*.55+(1-p)*.45,1e-8)
    a=center(anchor);n=center(near)
    return dict(shared_anchor=a,shared_near=n,shared_scale=blend(a,fine_plain,share),shared_near_scale=blend(n,fine_plain,share),shared_edge_scale=blend(a,fine_edge,share),shared_combined=blend(n,fine_edge,share))
