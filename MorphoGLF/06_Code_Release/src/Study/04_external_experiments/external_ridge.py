from wg_fine import subset
from wg_development import *
from wm_prepare import W,SEEDS
from functools import lru_cache
import torch.nn.functional as F
portable=PROJECT/'十物种自主研发_20261201/portable';sys.path.insert(0,str(portable))
from ridge import fit_ridge
@torch.inference_mode()
def maps(st,b):
 channels=st['channels'].cuda();coef=(st['coef']/st['std']).cuda();bias=(st['intercept']-(st['mean']*st['coef']/st['std']).sum()).cuda()
 x=b['features'].cuda().index_select(-1,channels).float();token=(x@coef+bias).clamp(0,1).reshape(-1,1,37,37);h,w=b['size'];acc=np.zeros((h,w),np.float32);wt=acc.copy()
 for n,(y,Y,a,A) in enumerate(b['windows']):
  ph,pw=Y-y,A-a;p=F.interpolate(token[n:n+1],(ph,pw),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
  if n==0:whole=p
  else:
   taper=(np.maximum(np.hanning(ph),.05)[:,None]*np.maximum(np.hanning(pw),.05)[None,:]).astype(np.float32);acc[y:Y,a:A]+=p*taper;wt[y:Y,a:A]+=taper
 local=np.divide(acc,wt,out=whole.copy(),where=wt>0)
 return whole,local
def minsize(p,v):
 n,z,s,_=cv2.connectedComponentsWithStats(((p>=.5)&v).astype('uint8'),connectivity=4);keep=s[:,4]>=256;keep[0]=False;return keep[z]
def run(dataset):
 wg=dataset=='wg';base=OUT if wg else W;root=(OUT/'ridge' if wg else W/'blind/ridge');root.mkdir(parents=True,exist_ok=True);p=protocol();spec=None if wg else json.loads((W/'split.json').read_text('utf8'));records=json.loads((base/'records.json').read_text('utf8'));torch.backends.cuda.matmul.allow_tf32=False
 keys=[(s,k,'random',f's{s}_k{k}') for s in p['seeds'] for k in p['budgets']] if wg else [(s,k,policy,f's{s}_k{k}_{policy}') for s in SEEDS for k in (4,8,16) for policy in ('random','farthest')]
 for r in records.values():
  if 'mask' in r:r.update(valid=r['valid_mask'])
 heads={};selection={}
 for s,k,policy,key in keys:
  sup=(p['seed_supports'][str(s)] if wg else spec['draws'][str(s)][policy])[:k];folder=root/key;folder.mkdir(exist_ok=True);dest=folder/'ridge.pt'
  if not dest.exists():
   st=fit_ridge(sup,records,lambda i:base/'features'/f'{i}.pt');tmp=dest.with_suffix('.tmp');torch.save(st,tmp);tmp.replace(dest)
  heads[key]=torch.load(dest,weights_only=True);selection[key]=dict(K=k,draw=s,policy=policy,source_ids=sup,ck_sha=engine.sha(dest))
 engine.atomic_json(root/'models.json',selection);rows=[];mnames=['ridge','ridge256','ridge_global','ridge_local','ridge_fine','ridge_fine_equal'];ids=p['query'] if wg else spec['held_003']
 for i in ids:
  b=torch.load(base/'features'/f'{i}.pt',map_location='cpu',weights_only=False);e=torch.load(base/('features_fine225' if wg else 'features_fine')/f'{i}.pt',map_location='cpu',weights_only=False);bf=dict(b,features=torch.cat([b['features'][:1],e['features']]),windows=b['windows'][:1]+e['windows'])
  v=np.ones(b['size'],bool) if wg else np.asarray(Image.open(records[i]['valid_mask']))>0;truth=np.asarray(Image.open(RAW/INDEX[i]['semantics']))>=2 if wg else None;bits=[];probs=[]
  for key,st in heads.items():
   whole,local=maps(st,b);_,fine=maps(st,bf);eq=(whole+local)*.5
   mm=[eq>=.5,minsize(eq,v),whole>=.5,local>=.5,fine>=.5,(whole+fine)*.5>=.5];bits.append(np.stack([np.packbits(x) for x in mm]));probs.append(np.stack([eq,fine]).astype(np.float32))
   if wg:
    for arm,m in zip(mnames,mm):rows.append(dict(model=key,K=selection[key]['K'],seed=selection[key]['draw'],tile=i,arm=arm,tp=(truth&m&v).sum(),fp=(~truth&m&v).sum(),fn=(truth&~m&v).sum()))
  bv=root/f'{i}.npz';tmp=bv.with_suffix('.tmp.npz');np.savez_compressed(tmp,keys=np.array(list(heads)),methods=np.array(mnames),shape=v.shape,binary=np.stack(bits),native_probability=np.stack(probs));tmp.replace(bv)
  print(i,flush=True)
 if wg:
  f=pd.DataFrame(rows);f.to_csv(root/'per_tile.csv',index=False);g=f.groupby(['K','seed','arm'])[['tp','fp','fn']].sum();g['IoU']=100*g.tp/(g.tp+g.fp+g.fn);g.to_csv(root/'by_draw.csv');print(g.groupby(['K','arm']).IoU.mean().round(3))
 engine.atomic_json(root/'completion.json',dict(tiles=len(ids),models=len(heads),source=engine.sha(portable/'ridge.py'),regularizer=.1,deterministic=True,archive_hashes={i:engine.sha(root/f'{i}.npz') for i in ids},official_test_labels_opened=False))
if __name__=='__main__':run(sys.argv[1])
