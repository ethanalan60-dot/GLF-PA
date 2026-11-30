import csv, hashlib, json, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights, ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

OUT=Path(__file__).resolve().parent

from baseline import DATA, encode, fit, decode, patch_target, resize, v2, v3

METHODS=('DINOv2','DINOv3','UNet-R34','DeepLabV3-R50')
BUDGETS=(4,8,16)
SEED=731
def load_plan():
    plan=json.loads((OUT/'比较协议.json').read_bytes())
    assert hashlib.sha256((DATA/'manifest.csv').read_bytes()).hexdigest()==plan['manifest_sha256']
    with (DATA/'manifest.csv').open(encoding='utf-8-sig') as f:
        idx={r['id']:r for r in csv.DictReader(f)}
    for n,s in plan['物种'].items():
        dev=set(s['开发集'])
        for k in BUDGETS:
            part=s['训练集'][str(k)]
            assert len(set(part))==k and not dev.intersection(part) and all(idx[i]['species']==n for i in dev.union(part))
            assert part==s['训练集']['16'][:k]
    return plan['物种'],idx

def rgb(r):
    with Image.open(DATA/r['image']) as im:return np.array(im.convert('RGB'))
def mask(r,key):
    with Image.open(DATA/r[key]) as im:return np.array(im)>0
def output(pred,r):
    valid=mask(r,'valid')
    px=cv2.resize(pred,(valid.shape[1],valid.shape[0]))>=.5
    px &= valid
    _,ids,stats,_=cv2.connectedComponentsWithStats(px.astype('uint8'),connectivity=4)
    keep=stats[:,4]>=256
    keep[0]=False
    return keep[ids],valid

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=resnet34(weights=ResNet34_Weights.DEFAULT)
        self.encoder.fc=nn.Identity()
        self.blocks=nn.ModuleList(nn.Sequential(
            nn.Conv2d(i,o,3,padding=1,bias=False),nn.GroupNorm(8,o),nn.ReLU(),
            nn.Conv2d(o,o,3,padding=1,bias=False),nn.GroupNorm(8,o),nn.ReLU())
            for i,o in ((768,128),(256,96),(160,64),(128,48)))
        self.head=nn.Conv2d(48,1,1)
    def forward(self,x):
        e=self.encoder
        a=e.relu(e.bn1(e.conv1(x)))
        b=e.layer1(e.maxpool(a))
        c=e.layer2(b)
        d=e.layer3(c)
        z=e.layer4(d)
        for block,skip in zip(self.blocks,(d,c,b,a)):
            z=block(torch.cat((F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip),dim=1))
        return F.interpolate(self.head(z),size=x.shape[-2:],mode='bilinear',align_corners=False)

def cm_input(r):
    a=cv2.resize(rgb(r),(320,320),interpolation=cv2.INTER_AREA)
    x=torch.as_tensor(a,device='cuda').permute(2,0,1).float()/255
    return (x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
def cm_fit(method,records):
    torch.manual_seed(SEED)
    if method=='UNet-R34':
        net=UNet()
        enc=net.encoder
    else:
        net=deeplabv3_resnet50(weights=None,weights_backbone=ResNet50_Weights.IMAGENET1K_V1,num_classes=1)
        enc=net.backbone
    net=net.cuda().to(memory_format=torch.channels_last)
    enc_params=list(enc.parameters())
    enc_ids={id(p) for p in enc_params}
    opt=torch.optim.AdamW([{'params':enc_params,'lr':.0001},{'params':[p for p in net.parameters() if id(p) not in enc_ids],'lr':.001}],weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=300,eta_min=1e-5)
    inputs=torch.stack([cm_input(r) for r in records])
    def map_mask(r,key):
        return cv2.resize(mask(r,key).astype('float32'),(320,320),interpolation=cv2.INTER_AREA)
    ys=torch.from_numpy(np.stack([[map_mask(r,k) for k in ('mask','valid')] for r in records])).cuda()
    for step in range(300):
        it=torch.randint(len(records),(4,),device='cuda')
        x,y=inputs[it],ys[it]
        if step%2:
            x=x.flip([-1]);y=y.flip([-1])
        x=x*(.85+.3*torch.rand((len(it),3,1,1),device='cuda'))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=net(x.contiguous(memory_format=torch.channels_last))
            logits=(z if isinstance(z,torch.Tensor) else z['out'])[:,0].float()
            gt,v=y.unbind(1)
            prob=logits.sigmoid()
            bw=(.55+.45*gt)*v
            loss=(F.binary_cross_entropy_with_logits(logits,gt,reduction='none')*bw).sum()/bw.sum().clamp_min(1)
            loss+=.35*(1-(2*(prob*gt*v).sum()+1)/((prob*v).sum()+(gt*v).sum()+1))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();schedule.step()
    return net.eval()

@torch.inference_mode()
def cm_pred(net,r):
    x=cm_input(r)[None]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=net(x.contiguous(memory_format=torch.channels_last))
    return (z if isinstance(z,torch.Tensor) else z['out'])[0,0].float().sigmoid().cpu().numpy()

def run(method,device):
    plan,idx=load_plan()
    torch.cuda.set_device(device);torch.set_num_threads(2);cv2.setNumThreads(1);torch.set_float32_matmul_precision('high')
    ver=int(method[-1]) if method.startswith('DINO') else None
    model=(v2.encoder() if ver==2 else v3.encoder('cuda')) if ver else None
    for species,s in plan.items():
        species_out=OUT/method/species
        pending=[k for k in BUDGETS if not (species_out/f'K{k}'/'result.json').exists()]
        if not pending:continue
        feats={}
        for k in pending:
            dest=species_out/f'K{k}'
            dest.mkdir(parents=True,exist_ok=True)
            ids=s['训练集'][str(k)]
            if ver:
                for i in ids+s['开发集']:
                    if i not in feats:feats[i]=encode(model,resize(rgb(idx[i])),ver).half()
                ex={i:(feats[i].float(),patch_target(resize(mask(idx[i],'mask').astype('uint8'),True)>0),patch_target(resize(mask(idx[i],'valid').astype('uint8'),True)>0)) for i in ids}
                head=fit(ex,ids)
                del ex
            else:head=cm_fit(method,[idx[i] for i in ids])
            torch.save(head.state_dict(),dest/'model.pt')
            counts=[]
            for i in s['开发集']:
                r=idx[i]
                prob=decode(head,feats[i].float()) if ver else cm_pred(head,r)
                pred,v=output(prob,r)
                Image.fromarray(pred.astype('uint8')*255).save(dest/(i+'.png'))
                gt=mask(r,'mask')&v
                counts.append(dict(id=i,tp=int((pred&gt).sum()),fp=int((pred&~gt).sum()),fn=int((~pred&gt).sum())))
            tp,fp,fn=(sum(r[key] for r in counts) for key in ('tp','fp','fn'))
            res=dict(method=method,species=species,K=k,seed=SEED,support=ids,dev=s['开发集'],IoU=tp/(tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),counts=counts)
            tmp=dest/'result.tmp'
            tmp.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8')
            tmp.replace(dest/'result.json')
            print(method,species,k,res['IoU'],flush=True)
            del head
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))

