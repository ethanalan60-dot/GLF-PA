"""Run image-only cross-domain inference. Save masks and review scores before label scoring."""
from pathlib import Path
import sys,time,json,math,hashlib
import cv2,numpy as np,pandas as pd,torch
from PIL import Image
from prepare import HERE,PROJECT,DATA,geometry,registry,windows,write_json,engine
sys.path.insert(0,str(HERE.parent))
from wg_development import logits
sys.path.insert(0,str(HERE.parents[1]/'02_methods'))
from unified_fine import scores,features_for_heads
from boundary_transfer import load_upsampler
from shared_readout import shared_scores
sys.path.insert(0,str(HERE.parents[1]/'03_internal_experiments/occurrence'))
from proposals import isolated_proposal_scores
WG=HERE.parent/'weedsgalore'
SEEDS=[17,42,2026]
ARMS=['whole','coarse_local','fixed_glf','aligned','near_aligned','fine','equal14','fine_direct_anyup','fine_boundary','scale_only','coarse_only','boundary_only','combined','shared_anchor','shared_near','shared_scale','shared_near_scale','shared_edge_scale','shared_combined']
class Reader:
 def __init__(self):self.engine=engine
 def logits(self,b,m):return logits(b,*m[:3])
def subset(b,idx):return dict(b,features=b['features'][idx],windows=[b['windows'][i] for i in idx])
def src_config():
 d=pd.read_csv(WG/'shape/per_tile.csv').query('K==16').groupby('seed').share.agg(['min','max'])
 assert list(d.index)==sorted(SEEDS) and (d['min']==d['max']).all()
 return {s:dict(head=str((WG/'runs'/f's{s}_k16_soft/head.pt').relative_to(PROJECT)),head_sha=engine.sha(WG/'runs'/f's{s}_k16_soft/head.pt'),support_shape_share=d['min'].loc[s]) for s in SEEDS}
def spec():
 return dict(dataset='EWIS1 v1, 88 external RGB images and all source-coded acquisition groups',roster_sha=engine.sha(HERE/'external_roster.csv'),rgb_headers_sha=engine.sha(HERE/'rgb_headers.csv'),geometry_sha=engine.sha(HERE/'geometry_roster_protocol.json'),seeds=SEEDS,methods=ARMS,source_checkpoints=src_config(),candidate_arms=['combined','shared_combined'],primary_candidate='The development-selected candidate must be signed externally before any target mask decoding',primary_comparators=['equal14','fine','fine_direct_anyup','fine_boundary','scale_only','coarse_only','boundary_only'],evaluation='Three single K16 source support draws; no EWIS1 labels used to fit, tune, or calibrate. All decision rules use threshold 0.5. All native pixels included, no connected-component pruning.',review='On each of the two frozen candidate hard masks, use 150 × 150 processed-pixel cores, including edge fragments. Rank isolated-view proposals (maximum of global/coarse-local >=0.35 with >=22 pixels and zero initial foreground overlap) with entropy tie-break, predictive entropy, view disagreement, alternation of proposal and entropy, and 32 reproducible random permutations by scene. Simulate oracle correction of selected regions; analyze survey-equivalent percentages, per-image weed cover error and all patch recovery at least half the area, omitting true patches <256 original pixels for this endpoint only. Budget 5/10/20% per image, rounded upwards. Weed cover MAE uses original native pixels.',code_sha={str(s.relative_to(PROJECT)):engine.sha(s) for s in [HERE/'predict.py',HERE/'prepare.py',HERE.parents[1]/'02_methods/shared_readout.py',HERE.parents[1]/'02_methods/unified_fine.py',HERE.parents[1]/'02_methods/support_boundary.py',HERE.parents[1]/'02_methods/boundary_transfer.py',HERE.parents[1]/'02_methods/refine.py',HERE.parents[1]/'03_internal_experiments/occurrence/proposals.py',HERE.parents[1]/'02_methods/upstream_anyup/anyup_multi_backbone.pth']})
def freeze():
 plan=spec();target=HERE/'prediction_plan.json'
 if target.exists():assert plan==json.loads(target.read_text('utf8'),object_hook=lambda d:{(int(k) if k in ['17','42','2026'] else k):v for k,v in d.items()})
 else:write_json(target.name,plan)
 return plan
def make_queue(i,seed,pg,pl,m):
 base=np.clip((pg+pl)*.5,1e-6,1-1e-6);ent=-base*np.log2(base)-(1-base)*np.log2(1-base);dis=np.abs(pg-pl);v=np.ones_like(m,dtype=bool)
 rg=[(a,b) for a in range(0,m.shape[0],150) for b in range(0,m.shape[1],150)]
 vals=isolated_proposal_scores(pg,pl,m,v,rg,core_size=150,min_pixels=22)
 rows=[]
 for t,((y,x),p) in enumerate(zip(rg,vals)):
  sl=np.s_[y:y+150,x:x+150];rows.append((t,y,x,p,ent[sl].mean(),dis[sl].mean(),v[sl].size))
 return pd.DataFrame(rows,columns=['region','y','x','proposal','entropy','disagreement','n_pixels']).assign(id=i,seed=seed)
@torch.inference_mode()
def main(shard=None):
 if shard not in [None,0,1]:raise ValueError(shard)
 suffix='' if shard is None else f'_shard{shard}'
 plan=freeze();models={k:engine.load_checkpoint(PROJECT/v['head'])[:4] for k,v in plan['source_checkpoints'].items()};r=Reader();net=load_upsampler()
 header=pd.read_csv(HERE/'rgb_headers.csv').set_index('id',verify_integrity=True)
 ll=registry() if shard is None else registry()[shard::2];rows=[];valid=np.ones((600,600),bool);start=time.time();torch.set_num_threads(3);cv2.setNumThreads(2)
 for j,row in enumerate(ll):
  i=row['id'];inputs=HERE/'features'/i;dest=HERE/'outputs'/i;dest.mkdir(exist_ok=True,parents=True)
  complete=dest/'hashes.json'
  if not complete.exists():
   begin=time.monotonic()
   while not (inputs/'matched_rgb.png').is_file():
    if time.monotonic()-begin>7200:raise RuntimeError('Feature process did not provide image '+i)
    time.sleep(2)
   with Image.open(inputs/'matched_rgb.png') as im:rgb=np.asarray(im.convert('RGB'))
   H,W=rgb.shape[:2];meta=header.loc[i];shape,boxes=geometry(int(meta.original_height),int(meta.original_width));assert shape==(H,W)
   target={(s,name):np.zeros((H,W),bool) for s in SEEDS for name in ARMS}
   smooth={(s,name):np.empty((H,W),np.float32) for s in SEEDS for name in ['g','l']}
   for k,(y,x,a,b,c,d) in enumerate(boxes):
    fp=inputs/f't{k:02d}.pt';tick=time.monotonic()
    while not fp.is_file():
     if time.monotonic()-tick>300:raise RuntimeError('Missing end-to-end feature '+str(fp))
     time.sleep(2)
    allb=torch.load(fp,map_location='cpu',weights_only=False);assert i==allb['source_id'] and k==allb['tile'] and allb['windows']==windows()
    coarse=subset(allb,list(range(5)));fine=subset(allb,[0]+list(range(5,14)))
    hi=features_for_heads(net,rgb[y:y+600,x:x+600],fine,models)
    for s,model in models.items():
     pgpl=engine.predict(coarse,*model);pg=pgpl['whole'];pl=pgpl['crops']
     q=scores(r,coarse,fine,model,hi[s],valid,plan['source_checkpoints'][s]['support_shape_share']);q.update(coarse_local=pl,fixed_glf=(pg+pl)*.5)
     q.update(shared_scores(coarse,fine,r.logits(coarse,model),r.logits(fine,model),rgb[y:y+600,x:x+600],valid,16,plan['source_checkpoints'][s]['support_shape_share'],q['fine'],q['fine_boundary']))
     sl=np.s_[a-y:b-y,c-x:d-x];to=np.s_[a:b,c:d]
     for arm in ARMS:target[s,arm][to]=q[arm][sl]>=.5
     smooth[s,'g'][to]=pg[sl];smooth[s,'l'][to]=pl[sl]
   queues=[]
   for s in SEEDS:
    for anchor in ['combined','shared_combined']:
     queues.append(make_queue(i,s,smooth[s,'g'],smooth[s,'l'],target[s,anchor]).assign(anchor=anchor))
    for arm in ARMS:
     file=dest/f's{s}_{arm}.png';Image.fromarray(target[s,arm]).save(file)
   pd.concat(queues).to_csv(dest/'review_scores.csv',index=False)
   files=sorted(list(dest.glob('*.png'))+[dest/'review_scores.csv']);assert len(files)==len(SEEDS)*len(ARMS)+1
   engine.atomic_json(complete,{f.name:engine.sha(f) for f in files})
  rows.append(dict(id=i,sha=engine.sha(complete)));write_json('prediction_progress'+suffix+'.json',dict(images=j+1,of=len(ll),seconds=time.time()-start));print(j+1,i,round(time.time()-start),flush=True)
 write_json('prediction_seal'+suffix+'.json',dict(images=rows,prediction_plan=engine.sha(HERE/'prediction_plan.json'),input_manifest=engine.sha(HERE/'input_manifest.json'),total_predictions=len(rows)*len(ARMS)*len(SEEDS),source_labels_read=0))
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else None)
