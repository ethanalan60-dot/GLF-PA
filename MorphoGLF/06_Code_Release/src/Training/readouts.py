import numpy as np
import torch
import torch.nn.functional as F
import cv2
from PIL import Image

cfg = {'methods': {'aligned': [0.72, 0.30857142857142855, 1.68]}}
design = {'epsilon': 0.001}

def direct_maps(logits, windows, h, w):
    shape = (h//4, w//4)
    numerators = [torch.zeros(shape, device='cuda') for _ in cfg['methods']['aligned']]
    denominators = [torch.zeros_like(x) for x in numerators]
    for n,(y0,y1,x0,x1) in enumerate(windows):
        ya,yb,xa,xb = y0//4,y1//4,x0//4,x1//4
        out = F.interpolate(logits[n:n+1].sigmoid(), (yb-ya,xb-xa), mode='bilinear',align_corners=False)[0,0]
        def taper(m):
            return (1-(2*torch.linspace(0,1,m,device='cuda')-1).abs()).clamp(.15,.75)/.75
        if n:
            local = taper(yb-ya)[:,None] * taper(xb-xa)[None,:]
        for weight,acc,wt in zip(cfg['methods']['aligned'], numerators, denominators):
            coef = local if n else weight
            acc[ya:yb,xa:xb] += coef*out
            wt[ya:yb,xa:xb] += coef
    return [cv2.resize((a/wt).cpu().numpy(), (w,h), interpolation=cv2.INTER_LINEAR) for a,wt in zip(numerators, denominators)]

def box(x,r):
    return cv2.boxFilter(x,-1,(2*r+1,2*r+1),normalize=True,borderType=cv2.BORDER_REFLECT_101)

class Guide:
    def __init__(self,path,valid):
        with Image.open(path) as im:
            rgb=np.asarray(im.convert('RGB'),dtype=np.float32)/255
        red,green,blue=rgb.transpose(2,0,1)
        self.x=.299*red+.587*green+.114*blue
        self.y=green-.5*(red+blue)
        self.valid=valid.astype(np.float32)
        self.cache={}
    def prepare(self,r):
        if r in self.cache:return self.cache[r]
        inv=1/np.maximum(box(self.valid,r),1e-6)
        def avg(v):return box(v*self.valid,r)*inv
        x,y=self.x,self.y;mx,my=avg(x),avg(y)
        a=np.maximum(0,avg(x*x)-mx*mx)+design['epsilon']
        b=avg(x*y)-mx*my
        d=np.maximum(0,avg(y*y)-my*my)+design['epsilon']
        det=np.maximum(a*d-b*b,1e-12)
        self.cache[r]=(inv,mx,my,d/det,-b/det,a/det)
        return self.cache[r]
    def refine(self,p,r):
        inv,mx,my,ia,ib,id_=self.prepare(r)
        def avg(v):return box(v*self.valid,r)*inv
        mp=avg(p)
        xp=avg(self.x*p)-mx*mp;yp=avg(self.y*p)-my*mp
        ax=ia*xp+ib*yp;ay=ib*xp+id_*yp
        bias=mp-ax*mx-ay*my
        return np.clip(avg(ax)*self.x+avg(ay)*self.y+avg(bias),0,1)

def logodds(x):
    v=x.clamp(.000001,.999999);return (v.log()-torch.log1p(-v)).clamp(-6,6)

def pool_direct(logits,windows,h,w,weight):
    shp=(h//4,w//4)
    mean,odds,second,den=[torch.zeros(shp,device='cuda') for _ in range(4)]
    for n,(y0,y1,x0,x1) in enumerate(windows):
        y0,y1,x0,x1=y0//4,y1//4,x0//4,x1//4
        a=F.interpolate(logits[n:n+1].sigmoid(),(y1-y0,x1-x0),mode='bilinear',align_corners=False)[0,0]
        def taper(m):return (1-(2*torch.linspace(0,1,m,device='cuda')-1).abs()).clamp(.15,.75)/.75
        c=weight if n==0 else taper(y1-y0)[:,None]*taper(x1-x0)[None,:]
        sl=np.s_[y0:y1,x0:x1]
        for canvas,val in ((mean,a),(odds,logodds(a)),(second,a*a)):canvas[sl]+=c*val
        den[sl]+=c
    mu=mean/den;sd=(second/den-mu*mu).clamp_min(0).sqrt()
    return [cv2.resize(t.cpu().numpy(),(w,h),interpolation=cv2.INTER_LINEAR) for t in (mu,(odds/den).sigmoid(),(mu+.35*sd).clamp(0,1))]

def native_mask(whole, crops, policy, valid, minimum):
    import cv2
    import numpy as np

    alpha = policy["alpha"]
    prob = alpha * whole + (1 - alpha) * crops
    assert prob.shape == valid.shape and np.isfinite(prob).all()
    binary = (prob.astype("float64") >= policy["threshold"]) & valid
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype("uint8"), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]
