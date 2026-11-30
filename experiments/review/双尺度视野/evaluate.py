from pathlib import Path
import ast,csv,os,sys
W=Path(__file__).resolve().parent;FIRST=W.parent/'引导滤波与分歧融合';OLD=W.parent/'视野与阈值调参'
ARCH=W.parents[1]/'teacher'
sys.path.insert(0,str(ARCH))
worker=int(sys.argv[1]);os.environ['CUDA_VISIBLE_DEVICES']=str(worker)
from protocol import PLAN,ENGINE,ENCODER,DATA,data_index,read,write,sha
from run import import_source
import cv2,numpy as np,torch
import torch.nn.functional as F
from PIL import Image
cv2.setNumThreads(1);torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
cfg=read(OLD/'design.json');design=read(FIRST/'design.json')
for path,needed in [(OLD/'evaluate.py',['mask','counts','direct_maps']),(FIRST/'evaluate.py',['Guide','box'])]:
    nodes=[n for n in ast.parse(path.read_text('utf-8-sig')).body if getattr(n,'name',None) in needed]
    exec(compile(ast.Module(nodes,type_ignores=[]),str(path),'exec'))
plan=read(PLAN);idx=data_index()
assert sha(ENGINE)==plan['source_sha256'][ENGINE.relative_to(ARCH.parents[1]).as_posix()] and sha(ENCODER)==plan['source_sha256'][ENCODER.relative_to(ARCH.parents[1]).as_posix()]
engine=import_source('scale_decoder',ENGINE);enc=import_source('scale_encoder',ENCODER)
backbone=enc.encoder('cuda')
with (W/'inherited.csv').open(encoding='utf-8-sig') as f:options=list(csv.DictReader(f))
def points(k,name):
    return sorted({(int(r['wi'])//100,int(r['ti']),int(r['wi'])%100) for r in options if r['family']==name and int(r['K'])==k})
def features(i,base,scale,rgb):
    h,w=base['size'];assert h==w==1024
    offsets=[0,(h-scale)//2,h-scale]
    windows=[(y,y+scale,x,x+scale) for y in offsets for x in offsets]
    path=W/'extra_features'/str(scale)/(i+'.pt')
    if not path.exists():
        feats=torch.stack([enc.features(backbone,rgb[y:y1,x:x1]).cpu().half() for y,y1,x,x1 in windows])
        assert feats.shape==(9,1369,1024) and torch.isfinite(feats).all()
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        torch.save(dict(id=i,windows=windows,image_sha=base['image_sha256'],weights=base['weights_sha256'],features=feats),tmp)
        tmp.replace(path)
    extra=torch.load(path,map_location='cpu',weights_only=False)
    assert extra['windows']==windows and extra['image_sha']==base['image_sha256'] and extra['weights']==base['weights_sha256']==backbone._iaps_encoder_metadata['weights_sha256']
    return dict(base,windows=[base['windows'][0]]+windows,features=torch.cat([base['features'][:1],extra['features']],dim=0))
def maps(bundle,head,mean,std,recipe):
    logits=[];h=head.register_forward_hook(lambda mod,args,out:logits.append(out.detach().float()))
    try:z=engine.predict(bundle,head,mean,std,recipe)
    finally:h.remove()
    whole,local=[z[a].astype('float16').astype('float32') for a in ('whole','crops')]
    return {'glf':[a*whole+(1-a)*local for a in cfg['methods']['glf']], 'aligned':direct_maps(logits[0],bundle['windows'],*bundle['size'])}
jobs=[j for j in plan['jobs'] if j['primary']]
for sp in list(dict.fromkeys(j['species'] for j in jobs))[worker::2]:
    images={}
    for job in [j for j in jobs if j['species']==sp]:
        k=job['K']
        for i in job['dev']:
            if i not in images:
                b=torch.load(ARCH/'冻结图像特征'/(i+'.pt'),map_location='cpu',weights_only=False)
                path=DATA/idx[i]['image'];assert sha(path)==b['image_sha256']
                with Image.open(path) as im:rgb=np.asarray(im.convert('RGB'))
                y=mask(DATA/idx[i]['mask']);v=mask(DATA/idx[i]['valid'])
                bundles={0:b,512:features(i,b,512,rgb),384:features(i,b,384,rgb)}
                images[i]=(bundles,y,v,cv2.countNonZero(y&v),Guide(path,v))
        for seed in cfg['seeds']:
            dest=W/'counts'/sp/str(k)/(str(seed)+'.json')
            if dest.exists():continue
            hist=W.parent/'heads'/sp/str(k)/str(seed)
            ref={r['id']:r for r in read(FIRST/'counts'/sp/str(k)/(str(seed)+'.json'))}
            headpath=(ARCH/'模型与预测'/sp/f'K{k}'/job['arm'] if seed==731 else hist)/'head.pt'
            head,mean,std,_,info=engine.load_checkpoint(headpath)
            assert info['training_ids']==job['training'] and info['seed']==seed
            rows=[]
            for i in job['dev']:
                bundles,y,v,npos,guide=images[i];row={'id':i,'glf':{},'aligned':{}}
                base=maps(bundles[0],head,mean,std,job['config'])
                for scale,bundle in bundles.items():
                    fine=maps(bundle,head,mean,std,job['config']) if scale else base
                    for fam in ('glf','aligned'):
                        for wi,ti,rad in points(k,fam):
                            prob=(base[fam][wi]+fine[fam][wi])*.5 if scale else base[fam][wi]
                            if rad:prob=guide.refine(prob,rad)
                            result=counts(prob,cfg['thresholds'][ti],v,y,npos)
                            if scale==0:assert result==ref[i][fam][f'{wi}_{ti}_{rad}']
                            row[fam][f'{wi*100+rad}_{ti}_{scale}']=result
                rows.append(row)
            write(dest,rows);print(sp,k,seed,flush=True)
