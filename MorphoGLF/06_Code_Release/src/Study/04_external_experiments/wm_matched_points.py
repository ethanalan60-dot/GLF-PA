from external_oof_fit import contexts
from wm_blind_dino import *
from calibration_policy import fit,arms,THRESHOLDS
def run():
 _,cal,rs,jobs,p=contexts('wm');sp=json.loads((W/'split.json').read_text('utf8'));root=W/'blind/matched_points';root.mkdir(parents=True,exist_ok=True)
 engine.atomic_json(root/'design.json',dict(thresholds=THRESHOLDS,source=engine.sha(HERE/'calibration_policy.py'),unit='per model and arm across OOF support images, all 3 optimizer seeds; fixed 0.5 also retained',query_ground_truth_open=False,model='Five-view training decoder. Extra 14-view-trained heads contrasted at common fixed 0.5.'))
 while not (cal/'probability_completion.json').exists():time.sleep(3)
 pars=json.loads((W/'blind/dino/models.json').read_text('utf8'));models={};settings={};tic=perf_counter()
 for key,sup,k in jobs:
  for seed in [731,17,2026]:
   name=key if seed==731 else f'{key}_o{seed}';h,mu,sd,cfg,_=engine.load_checkpoint(W/'runs'/name/'soft/head.pt');c=fit(cal,key,seed,k,cfg['architecture']);settings[name]=c;models[name]=((h,mu,sd,cfg),k,pars[key]['share'],c,key,seed)
 engine.atomic_json(root/'thresholds.json',settings)
 for i in sp['held_003']:
  out=root/f'{i}.npz'
  if out.exists():continue
  t=perf_counter();loc={}
  for table in ('branches','multiseed'):
   tableDir=W/'blind'/table;ref=tableDir/f'{i}.npz';grid=tableDir/'continuous'/f'{i}.npy'
   while not(ref.exists() and grid.exists()):time.sleep(2)
   with np.load(ref) as f:keys=f['keys'].tolist()
   loc[table]=(keys,np.load(grid,mmap_mode='r'))
  with np.load(W/'blind/ridge'/f'{i}.npz') as rr:rids=rr['keys'].tolist();rp=rr['native_probability']
  b=torch.load(W/'features'/f'{i}.pt',map_location='cpu',weights_only=False);f=torch.load(W/'features_fine'/f'{i}.pt',map_location='cpu',weights_only=False);bf=dict(b,features=torch.cat([b['features'][:1],f['features']]),windows=b['windows'][:1]+f['windows']);bits=[];names=[]
  for key,((h,mu,sd,cfg),k,s,c,base,seed) in models.items():
   keys,ns=loc['branches' if seed==731 else 'multiseed'];near,edge=ns[keys.index(key),:2];r,rf=rp[rids.index(base)]
   pa=aligned(b,logits(b,h,mu,sd));fine=engine.predict(bf,h,mu,sd,cfg)['crops'];qq=arms(dict(aligned=pa,near=near,edge=edge,fine=fine,ridge=r,ridge_fine=rf),s,cfg['architecture']);group=[];methodnames=[]
   for arm,a in qq.items():
    for policy,tau in [('fixed',.5),('oof',c[arm]['tau'])]:methodnames.append(f'cm_{arm}_{policy}');group.append(np.packbits(a>=tau))
   if names:assert names==methodnames
   else:names=methodnames
   bits.append(np.stack(group))
  tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,keys=np.array(list(models)),methods=np.array(names),shape=b['size'],binary=np.stack(bits));tmp.replace(out);print(i,round(perf_counter()-t,1),flush=True)
 engine.atomic_json(root/'completion.json',dict(tiles=len(sp['held_003']),models=len(models),archive_hashes={i:engine.sha(root/f'{i}.npz') for i in sp['held_003']},operating_points=engine.sha(root/'thresholds.json'),heldout_reference_opened=False))
if __name__=='__main__':run()
