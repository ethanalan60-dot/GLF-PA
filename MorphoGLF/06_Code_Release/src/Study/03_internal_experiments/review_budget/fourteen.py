import os
from predict import out,root,repo,plane,load,write,digest,descriptors
import os,sys,time
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
from PIL import Image
sys.path[:0]=[str(root/'十物种自主研发_20261201/round1'),str(out.parents[1]/'02_methods'),str(out.parent/'occurrence')]
from historical import Historical,REVIEW
from unified_fine import prepare_fine_bundle,features_for_heads,scores,edge_share
from boundary_transfer import load_upsampler
from proposals import isolated_proposal_scores
from evaluate import run
from collections import defaultdict
torch.set_num_threads(2);cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
torch.backends.cudnn.benchmark=True

def prepare_tile(reader,net,models,shares,tile,folders,geo,meta,budgets,version,extras):
 v=plane(root/'dataset'/meta.loc[tile,'valid']);rgb=np.array(Image.open(root/'dataset'/meta.loc[tile,'image']).convert('RGB'))
 c=reader.bundle(tile)
 x=torch.load(REVIEW/'双尺度视野/extra_features/384'/(tile+'.pt'),map_location='cpu',weights_only=False)
 f=prepare_fine_bundle(c,x);tic=time.perf_counter();hi=features_for_heads(net,rgb,f,models)
 anyup_seconds=time.perf_counter()-tic;pixel=abs(geo.loc[tile,'gsd_x_m']*geo.loc[tile,'gsd_y_m'])
 for key,mod in models.items():
  local_path=folders[key]/(tile+'_scores.csv.gz')
  if local_path.exists():continue
  start=time.perf_counter();p=scores(reader,c,f,mod,hi[key],v,shares[key])
  modes=('combined','fine','fine_boundary','equal14')
  if version in ('fourteen_shared','fourteen_conditional'):
   from shared_readout import shared_scores
   p.update(shared_scores(c,f,reader.logits(c,mod),reader.logits(f,mod),rgb,v,budgets[key],shares[key],p['fine'],p['fine_boundary']))
   modes=('shared_anchor','shared_near','shared_combined','shared_edge_scale')
  if version=='fourteen_conditional':
   from ridge_fusion import ridge_probability
   from linear_consensus import scores as conditional
   from support_boundary import blend
   oh,state=extras[key];prev=torch.backends.cuda.matmul.allow_tf32
   try:
    torch.backends.cuda.matmul.allow_tf32=False
    rp=ridge_probability(state,c)
   finally:torch.backends.cuda.matmul.allow_tf32=prev
   q=conditional(p['equal14'],p['shared_combined'],rp,mod[3]['architecture'])
   th=blend(p['shared_near'],p['fine_boundary'],oh)
   p.update(q);p['thin_conditional']=conditional(p['equal14'],th,rp,mod[3]['architecture'])['spatial_conditional'];p['ridge']=rp
   modes=('simple_conditional','spatial_conditional','thin_conditional','ridge')
   np.savez(folders[key]/(tile+'_component_probabilities.npz'),whole=p['whole'],fine=p['fine'],fine_edge=p['fine_boundary'],near=p['shared_near'],ridge=rp,equal14=p['equal14'])
  masks={};table=[];views=np.abs(p['whole']-p['fine'])
  for mode in modes:
   prob=p[mode];mask=(prob>=.5)&v;masks[mode]=np.packbits(mask)
   rows=descriptors(prob,views,mask,v,pixel,tile)
   suggested=isolated_proposal_scores(p['whole'],p['fine'],mask,v,[(z['y'],z['x']) for z in rows])
   for rec,z in zip(rows,suggested):rec.update(readout=mode,proposal=z)
   table+=rows
  np.savez_compressed(folders[key]/(tile+'.npz'),**masks)
  pd.DataFrame(table).to_csv(local_path,index=False)
  write(folders[key]/(tile+'_time.json'),dict(seconds_readout_and_four_queues=time.perf_counter()-start,anyup_shared_heads_seconds=anyup_seconds,heads_per_tile=len(models),device=torch.cuda.get_device_name(),cumulative_peak_bytes=torch.cuda.max_memory_allocated()))
def export_queues(key,fold,details,share,version):
 scores=pd.concat([pd.read_csv(x) for x in fold.glob('*_scores.csv.gz')],ignore_index=True)
 info=load(out/'calibrated'/key/'finished.json')
 original=pd.read_csv(out/'calibrated'/key/'additional_orders.csv.gz')
 extra=[]
 for mode,g in scores.groupby('readout'):
  g=g.sort_values(['tile','y','x']).reset_index(drop=True)
  prior=original.query("readout=='glf' and policy=='calibrated risk'").sort_values('rank').region_index.tolist()
  assert sorted(prior)==list(range(len(g)))
  reserve=prior[4::5]
  for policy,cols in [('isolated proposals',['proposal','entropy']),('reserved entropy',['entropy'])]:
   seq=g.sort_values(cols+['tile','y','x'],ascending=[False]*len(cols)+[True,True,True]).index.tolist()
   free=set(seq)-set(reserve)
   for rank in range(1,len(seq)+1):
    if rank%5==0:i=reserve[rank//5-1]
    else:i=next(i for i in seq if i in free);free.remove(i)
    extra.append((mode,policy,0,rank,i))
 scores.to_csv(fold/'region_scores.csv.gz',index=False)
 pd.DataFrame(extra,columns=original.columns).to_csv(fold/'additional_orders.csv.gz',index=False)
 method={'fourteen':'unified_fine','fourteen_shared':'shared_readout','fourteen_conditional':'linear_consensus'}[version]
 write(fold/'finished.json',dict(**info,shape_fraction=share,query_tiles=details['query_tiles'],protocol_sha=digest(out/(version+'_protocol.json')),method_sha=digest(out.parents[1]/'02_methods'/(method+'.py'))))
def main(version='fourteen'):
 assert version in ('fourteen','fourteen_shared','fourteen_conditional')
 b=pd.read_csv(out/'bindings.csv').query("arm=='kcenter'").drop_duplicates('head_key')
 geo=pd.read_csv(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'thesis/最终润色_20261125/源件/数据/空间与角色索引.csv')).set_index('image_id')
 meta=pd.read_csv(repo/'dataset/manifest.csv').set_index('id')
 reader=Historical();net=load_upsampler()
 for sp,df in b.groupby('species',sort=False):
  folders={r.head_key:out/version/r.head_key for r in df.itertuples()};live={k:j for k,j in folders.items() if not (j/'finished.json').exists()}
  if not live:continue
  models={};shares={};messages={};extras={}
  for k,folder in live.items():
   folder.mkdir(exist_ok=True,parents=True)
   rec=load(out/'predictions'/k/'finished.json');messages[k]=rec
   assert digest(rec['weight'])==rec['sha256']
   m=reader.engine.load_checkpoint(rec['weight']);assert m[-1]['training_ids']==rec['support'];models[k]=m[:4]
   shares[k]=edge_share([(plane(root/'dataset'/meta.loc[i,'mask']),plane(root/'dataset'/meta.loc[i,'valid'])) for i in rec['support']])
   if version=='fourteen_conditional':
    import hashlib
    from support_opening import share as opening_share
    oh=opening_share([(plane(root/'dataset'/meta.loc[i,'mask']),plane(root/'dataset'/meta.loc[i,'valid'])) for i in rec['support']])
    rid=hashlib.sha256('\n'.join(sorted(rec['support'])).encode()).hexdigest()
    stored=root/'同支持名单末层岭回归_20261205'/sp/rid
    report=load(stored/'result.json');assert set(report['support'])==set(rec['support']) and digest(stored/'head.pt')==report['checkpoint']
    extras[k]=(oh,torch.load(stored/'head.pt',map_location='cpu',weights_only=False))
    write(folder/'ridge_binding.json',dict(path=str(stored/'head.pt'),sha256=report['checkpoint'],support=rec['support'],architecture=m[3]['architecture'],opening_fraction=oh))
  ids=messages[next(iter(live))]['query_tiles']
  for tile in ids:
   if not all((p/(tile+'_scores.csv.gz')).exists() for p in live.values()):prepare_tile(reader,net,models,shares,tile,live,geo,meta,{k:messages[k]['K'] for k in live},version,extras)
  for k in live:export_queues(k,live[k],messages[k],shares[k],version)
  print(sp,len(live),'heads',len(ids),'tiles',flush=True)
 run(version)
if __name__=='__main__':main(*sys.argv[1:])

