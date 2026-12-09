"""Retrain matched heads on the same K labelled supports using all fourteen views."""
from wm_blind_dino import *
def run():
 sp=json.loads((W/'split.json').read_text('utf8'));rs=json.loads((W/'records.json').read_text('utf8'));root=W/'blind/dino14';root.mkdir(parents=True,exist_ok=True)
 cache={};params={};models={};tic=perf_counter();config=protocol()['config']
 def read(i):
  b=torch.load(W/'features'/f'{i}.pt',map_location='cpu',weights_only=False);f=torch.load(W/'features_fine'/f'{i}.pt',map_location='cpu',weights_only=False)
  assert f['image_sha256']==b['image_sha256'];return dict(b,features=torch.cat([b['features'],f['features']]),windows=b['windows']+f['windows'])
 for i in sp['supports_004']:cache[i]=read(i)
 for seed in SEEDS:
  for k in sp['selected_budgets']:
   for policy in ['random','farthest']:
    sup=sp['draws'][str(seed)][policy][:k];key=f's{seed}_k{k}_{policy}';folder=W/'runs'/key/'soft14';h,mu,sd,cfg,_=fit_head(k,731,sup,rs,cache,'soft',folder,config[str(k)])
    share=sb.edge_share([(np.asarray(Image.open(rs[j]['mask']))>0,np.asarray(Image.open(rs[j]['valid_mask']))>0) for j in sup])
    models[key]=(h,mu,sd,cfg);params[key]=dict(share=share,head=engine.sha(folder/'head.pt'))
 engine.atomic_json(root/'models.json',params);del cache;net=bt.load_upsampler();methods=['aligned14','fine14','fine_direct14','fine_boundary14','shape_fine14']
 for i in sp['held_003']:
  out=root/f'{i}.npz'
  if out.exists():continue
  t=perf_counter();b=read(i);bc=subset(b,list(range(5)));bf=subset(b,[0]+list(range(5,14)));rgb=np.asarray(Image.open(rs[i]['image']));v=np.asarray(Image.open(rs[i]['valid_mask']))>0
  high={key:[] for key in models}
  for z in bt.feature_views(net,rgb,bf['features'],bf['windows']):
   for key,m in models.items():high[key].append(bt.read_head(z,m))
  bits=[]
  for key,(h,mu,sd,cfg) in models.items():
   fine=engine.predict(bf,h,mu,sd,cfg)['crops'];lf=logits(bf,h,mu,sd);lc=logits(bc,h,mu,sd);pa=aligned(bc,lc);near=refine(pa,lc,bc['features'],bc['windows'],v)['agreement_memory']
   fc=bt.reconstruct(fine,high[key],lf,bf['windows'],v);mix=sb.blend(near,fc['boundary_transfer'],params[key]['share']);bits.append(np.stack([np.packbits(x>=.5) for x in [pa,fine,fc['anyup_direct'],fc['boundary_transfer'],mix]]))
  tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,keys=np.array(list(models)),methods=np.array(methods),shape=v.shape,binary=np.stack(bits));tmp.replace(out);print(i,round(perf_counter()-t,1),flush=True)
 engine.atomic_json(root/'completion.json',dict(tiles=len(sp['held_003']),models=len(models),methods=methods,new_fits=30,seconds=perf_counter()-tic,archive_hashes={i:engine.sha(root/f'{i}.npz') for i in sp['held_003']},held_003_labels_read=False))
if __name__=='__main__':run()
