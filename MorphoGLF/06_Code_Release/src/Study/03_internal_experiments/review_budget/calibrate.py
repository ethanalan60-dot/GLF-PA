import os
from predict import *
from refine_round1 import refine
from evaluate import queue
from functools import lru_cache
import gc
sys.path.insert(0,os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'src/study_tasks'))
import risk
sys.path.insert(0,str(root/'审核范围评价_20261126/脚本'))
import queue_build
torch.set_num_threads(2);cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
torch.backends.cudnn.benchmark=True
@lru_cache(maxsize=32)
def bundle(i):
 b=torch.load(feature_path(i),map_location='cpu',weights_only=False)
 assert b['source_id']==i
 return b
@lru_cache(maxsize=32)
def grid(i):return risk.unit(bundle(i)['features'][0].float().numpy())
risk.grid=grid
meta=pd.read_csv(repo/'dataset/manifest.csv').set_index('id')
geo=pd.read_csv(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'thesis/最终润色_20261125/源件/数据/空间与角色索引.csv')).set_index('image_id')
def record(i):
 r=meta.loc[i];data=root/'dataset';raw=data/r['mask'];assert digest(raw)==r.mask_sha256
 dest=out/'support_targets'/(i+'.png');dest.parent.mkdir(exist_ok=True)
 if not dest.exists():Image.fromarray(plane(raw).astype('uint8')).save(dest)
 return dict(id=i,split='train',image=str(data/r.image),image_sha256=r.image_sha256,mask=str(dest),mask_sha256=digest(dest),valid_mask=str(data/r.valid),valid_sha256=r.valid_sha256)
def maps(i,model):
 b=bundle(i);v=plane(root/'dataset'/meta.loc[i,'valid']);xs=[]
 hook=model[0].register_forward_hook(lambda m,a,o:xs.append(o.detach().float()))
 try:d=decoder.predict(b,*model)
 finally:hook.remove()
 g,l=[d[k].astype('float16').astype('float32') for k in ('whole','crops')]
 anchor=(g+l)*.5
 improved=refine(anchor,xs[0],b['features'],b['windows'],v)['agreement_memory']
 return {'glf':(g,l,anchor),'agreement':(g,l,improved)}
def main():
 bindings=pd.read_csv(out/'bindings.csv').query("arm=='kcenter'").drop_duplicates('head_key')
 ctx=load(multi/'tasks.json')['contexts']
 fixed=load(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'manifests/fixed/pilot_fixed_dev116.json'))['by_species']
 for row in bindings.itertuples():
  dest=out/'calibrated'/row.head_key;dest.mkdir(parents=True,exist_ok=True)
  if (dest/'finished.json').exists():continue
  t=time.perf_counter();sp=row.species;spec=ctx[row.context_key]['spec'];sup=spec['support']
  modes=['glf','agreement']; held={m:[] for m in modes}
  folds=risk.folds(sp,sup);write(dest/'folds.json',folds)
  for fold in folds:
   train=fold['train'];check=fold['held'];assert not set(train)&set(check) and set(train+check)<=set(sup)
   fd=dest/('fold'+str(fold['fold']))
   if not (fd/'head.pt').exists():decoder.fit([bundle(i) for i in train],[record(i) for i in train],731,spec['config'],fd)
   m=decoder.load_checkpoint(fd/'head.pt')
   assert set(m[-1]['training_ids'])==set(train)
   proto=risk.proto(train)
   for i in check:
    pred=maps(i,m[:4]);gt=plane(root/'dataset'/meta.loc[i,'mask'])
    for k in modes:
     rows,_=risk.make_features(i,pred[k],proto,gt);held[k]+=rows
  full=risk.proto(sup);m=decoder.load_checkpoint(Path(ctx[row.context_key]['source731'])/'head.pt')
  assert m[-1]['training_ids']==sup and not set(sup)&set(fixed[sp])
  weights={k:risk.ridge(held[k],risk.NAMES) if held[k] else None for k in modes};write(dest/'error_estimators.json',weights)
  readouts={k:[] for k in modes};vectors={k:[] for k in modes};summ=[];queues=[]
  for i in sorted(fixed[sp]):
   pred=maps(i,m[:4]);v=plane(root/'dataset'/meta.loc[i,'valid'])
   pix=abs(geo.loc[i,'gsd_x_m']*geo.loc[i,'gsd_y_m']);masks={}
   for k in modes:
    pp=pred[k];ro,vec=risk.make_features(i,pp,full);readouts[k]+=ro;vectors[k].append(vec)
    mask=risk.clean(pp[2],v);masks[k]=np.packbits(mask)
    basic=descriptors(pp[2],np.abs(pp[0]-pp[1]),mask,v,pix,i)
    assert all((a['x'],a['y'])==(bb['x'],bb['y']) for a,bb in zip(basic,ro))
    for a in basic:a['readout']=k
    summ+=basic
   np.savez_compressed(dest/(i+'.npz'),**masks)
  base=pd.DataFrame(summ)
  for k in modes:
   items=readouts[k];emb=np.concatenate(vectors[k]);s=base[base.readout==k].copy().reset_index(drop=True)
   assert list(s.tile)==[i['image_id'] for i in items]
   if weights[k]:
    fn,fp=risk.score_model(items,weights[k])
    for j,it in enumerate(items):it.update(risk_pixels=float((fn[j]+fp[j])*it['valid_pixels']),no_proto_pixels=0.)
    legacy,_=risk.queues(sp,items,emb,True)
    sets,_,_=queue_build.full_orders(sp,items,emb,legacy)
    for (arm,rep),ix in sets.items():
     tag={'区域风险':'calibrated risk','随机选择':'stratified random','预测熵':'diverse entropy','全图与局部分歧':'diverse disagreement'}[arm]
     queues+= [(k,tag,rep,z+1,j) for z,j in enumerate(ix)]
    s['signed']=(fp-fn)*s.area;s['uncertainty']=(fp+fn)*s.area
    ix=queue(s,sp)['signed area',0];queues += [(k,'calibrated area',0,z+1,j) for z,j in enumerate(ix)]
   else:
    ix=queue(s,sp)['entropy',0];queues += [(k,'entropy fallback',0,z+1,j) for z,j in enumerate(ix)]
  base.to_csv(dest/'region_scores.csv.gz',index=False)
  pd.DataFrame(queues,columns=['readout','policy','rep','rank','region_index']).to_csv(dest/'additional_orders.csv.gz',index=False)
  area=sum(plane(root/'dataset'/meta.loc[i,'valid']).sum()*abs(geo.loc[i,'gsd_x_m']*geo.loc[i,'gsd_y_m']) for i in sup)
  write(dest/'finished.json',dict(species=sp,K=int(row.K),support=sup,support_area_m2=area,fold_count=len(folds),fit_seconds_including_prediction=time.perf_counter()-t,reviewed_labels_accessed_by_fitter=sup))
  print(sp,row.K,row.salt,len(folds),flush=True);gc.collect()
if __name__=='__main__':main()

