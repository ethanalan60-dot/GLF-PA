from pathlib import Path
import sys,cv2,torch
import numpy as np
from torch import nn
import torch.nn.functional as F
DATA=Path(__file__).resolve().parents[2]/"dataset"
sys.path.insert(0,str(DATA.parent/"models"))
import dinov3_encoder as v3
import dinov2_baseline as v2
VIEWS=[(0,0,1024)]+[(y,x,640) for y in (0,384) for x in (0,384)]
def resize(array,nearest=False):
    return cv2.resize(array,(1024,1024),interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC)

def encode(model, rgb, version):
    size=592 if version==3 else 518
    image=torch.as_tensor(rgb,device='cuda').permute(2,0,1)[None].float()/255.
    views=torch.cat([F.interpolate(image[:,:,y:y+s,x:x+s],(size,size),mode='bicubic',align_corners=False,antialias=True) for y,x,s in VIEWS])
    views=(views-views.new_tensor(v3.MEAN)[None,:,None,None])/views.new_tensor(v3.STD)[None,:,None,None]
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        raw=model.forward_features(views)
        features=raw[:,model.num_prefix_tokens:] if version==3 else raw['x_norm_patchtokens']
        return features.float()

def patch_target(img):
    return torch.from_numpy(np.stack([cv2.resize(img[y:y+s,x:x+s].astype(np.float32),(37,37),interpolation=cv2.INTER_AREA).reshape(-1) for y,x,s in VIEWS])).cuda()

class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(1024))
        self.register_buffer('scale',torch.ones(1024))
        self.register_buffer('centers',torch.zeros(80,1024))
        self.register_buffer('radius',torch.tensor(0.))
        self.net=nn.Sequential(nn.Linear(1024,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
        self.skip=nn.Linear(1024,1)
    def logits(self,x):
        z=((x-self.mean)/self.scale).clamp(-6,6)
        return self.net(z).squeeze(-1)+self.skip(z).squeeze(-1)
    def predict(self,x):
        logits=self.logits(x)
        sim=(F.normalize(x,dim=-1)@self.centers.T).amax(-1)
        # Downweight patches well outside the observed foreground feature distribution.
        return (logits-22.*F.relu(self.radius-sim)).sigmoid()

def fit(examples,ids):
    torch.manual_seed(731)
    x=torch.cat([examples[k][0].flatten(0,1) for k in ids])
    y=torch.cat([examples[k][1].flatten() for k in ids])
    v=torch.cat([examples[k][2].flatten() for k in ids])
    pos=torch.where((y>=.85)&(v>.99))[0]
    unknown=torch.where((y<=.08)&(v>.99))[0]
    assert min(len(pos),len(unknown))>80
    net=Probe().cuda()
    net.mean.copy_(x.mean(0));net.scale.copy_(x.std(0).clamp_min(.15))
    all_pos=F.normalize(x[pos[torch.randperm(len(pos),device='cuda')[:24000]]],dim=-1)
    centers=all_pos[:80]
    for _ in range(12):
        best=(all_pos@centers.T).argmax(1)
        sums=torch.zeros_like(centers).index_add_(0,best,all_pos)
        centers=F.normalize(torch.where(sums.norm(dim=1,keepdim=True)>0,sums,centers),dim=-1)
    net.centers.copy_(centers)
    net.radius.copy_(torch.quantile((all_pos@centers.T).amax(1),.075))
    opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.02)
    for step in range(400):
        ip=pos[torch.randint(len(pos),(512,),device='cuda')]
        iu=unknown[torch.randint(len(unknown),(512,),device='cuda')]
        p,u=net.logits(x[torch.cat([ip,iu])]).chunk(2)
        # Positive vs unlabeled contrast. Bounded down-weighted unlabeled loss limits influence of omissions.
        loss=F.softplus(-p).mean()+.65*(1-(1-u.sigmoid()).clamp_min(1e-5).pow(.5)).mean()/.5
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return net.eval()

@torch.no_grad()
def decode(net,z):
    p=net.predict(z).reshape(-1,1,37,37)
    accum=torch.zeros((256,256),device='cuda'); wt=torch.zeros_like(accum)
    for i,(y,x,s) in enumerate(VIEWS):
        y,x,s=y//4,x//4,s//4
        a=F.interpolate(p[i:i+1],(s,s),mode='bilinear',align_corners=False)[0,0]
        span=torch.linspace(0,1,s,device='cuda')
        taper=(1-(2*span-1).abs()).clamp(.15,.75)/.75
        w=.72 if i==0 else taper[:,None]*taper[None,:]
        accum[y:y+s,x:x+s]+=w*a; wt[y:y+s,x:x+s]+=w
    return (accum/wt).cpu().numpy()
