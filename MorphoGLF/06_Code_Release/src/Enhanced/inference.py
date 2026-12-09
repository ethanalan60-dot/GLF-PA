"""Apply a fitted GLF-PA head to one RGB tile using the archived 14-view decoder."""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json,sys
import cv2,numpy as np,torch
from PIL import Image
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def logits(b,m):
 head,mean,std,c=m
 x=b['features'].to('cuda',dtype=torch.float32)
 x=((x-mean)/std).clamp(-10,10).transpose(1,2).reshape(-1,1024,37,37).contiguous(memory_format=torch.channels_last)
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=c['amp']):return head(x).detach().float()
def windows(h,w):
 hc,wc=round(h*5/8),round(w*5/8);hf,wf=round(h*3/8),round(w*3/8)
 main=[[0,h,0,w]]+[[y,y+hc,x,x+wc] for y in (0,h-hc) for x in (0,w-wc)]
 fine=[[y,y+hf,x,x+wf] for y in [0,round((h-hf)/2),h-hf] for x in [0,round((w-wf)/2),w-wf]]
 return main,fine
def run(args):
 params=read(args.config);base=Path(args.config).resolve().parent
 models_path=Path(args.models_dir).resolve() if args.models_dir else (HERE.parent/'GLF-PA_v1.0.1/models')
 if not models_path.is_dir():models_path=HERE.parents[1]/'开源发布_20261130/GLF-PA/models'
 sys.path.insert(0,str(models_path))
 import decoder_engine as engine
 import dinov3_encoder as encoder
 from unified_fine import scores,features_for_heads,prepare_fine_bundle
 from shared_readout import shared_scores
 from boundary_transfer import load_upsampler
 torch.set_num_threads(2);cv2.setNumThreads(1)
 torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True;torch.backends.cudnn.benchmark=True
 ck=base/params['checkpoint']
 if digest(ck)!=params['head_sha256']:raise ValueError('Head checkpoint does not match the fitted configuration')
 rgb=np.asarray(Image.open(args.image).convert('RGB'));v=np.ones(rgb.shape[:2],bool) if not args.valid else np.asarray(Image.open(args.valid).convert('L'))>0
 if v.shape!=rgb.shape[:2]:raise ValueError('Image and valid area must use the same grid')
 imgsha=digest(args.image)
 if args.coarse_cache or args.fine_cache:
  if not (args.coarse_cache and args.fine_cache):raise ValueError('Both feature caches are needed')
  c=torch.load(args.coarse_cache,map_location='cpu',weights_only=False);ex=torch.load(args.fine_cache,map_location='cpu',weights_only=False)
  if imgsha!=c['image_sha256']:raise ValueError('Coarse cache belongs to another RGB image')
  f=prepare_fine_bundle(c,ex)
 else:
  net=encoder.encoder('cuda');co,fi=windows(*v.shape)
  def encode(ws):return torch.stack([encoder.features(net,rgb[y:Y,x:X]).detach().cpu().half() for y,Y,x,X in ws])
  c={'features':encode(co),'windows':co,'size':list(v.shape),'image_sha256':imgsha,'weights_sha256':net._iaps_encoder_metadata['weights_sha256']}
  extra={'features':encode(fi),'windows':fi,'image_sha':imgsha,'weights':c['weights_sha256']}
  f=prepare_fine_bundle(c,extra);del net;torch.cuda.empty_cache()
 model=engine.load_checkpoint(ck);ids=model[-1]['training_ids']
 if len(ids)!=params['K'] or set(ids)!=set(params['support_ids']):raise ValueError('Head and support roster disagree')
 m=model[:4];net=load_upsampler();hi=features_for_heads(net,rgb,f,{'head':m})['head']
 reader=SimpleNamespace(engine=engine,logits=logits)
 q=scores(reader,c,f,m,hi,v,params['support_edge_fraction'])
 q.update(shared_scores(c,f,logits(c,m),logits(f,m),rgb,v,params['K'],params['support_edge_fraction'],q['fine'],q['fine_boundary']))
 method=args.method or params['readout']
 if method in ('spatial_conditional','simple_conditional','thin_conditional','ridge'):
  from linear_consensus import scores as conditional
  from ridge_fusion import ridge_probability
  from support_boundary import blend
  if m[3]['architecture']=='linear' or method=='ridge':
   ridge_path=base/params['ridge_checkpoint']
   if digest(ridge_path)!=params['ridge_sha256']:raise ValueError('Ridge checkpoint mismatch')
   state=torch.load(ridge_path,map_location='cpu',weights_only=False)
   old=torch.backends.cuda.matmul.allow_tf32
   try:
    torch.backends.cuda.matmul.allow_tf32=False
    rp=ridge_probability(state,c)
   finally:torch.backends.cuda.matmul.allow_tf32=old
  else:rp=np.zeros_like(q['fine'])
  q.update(conditional(q['equal14'],q['shared_combined'],rp,m[3]['architecture']));q['ridge']=rp
  if method=='thin_conditional':
   thin=blend(q['shared_near'],q['fine_boundary'],params['support_opening_fraction'])
   q['thin_conditional']=conditional(q['equal14'],thin,rp,m[3]['architecture'])['spatial_conditional']
 prob=q[method];threshold=float(params.get('operating_threshold',.5));mask=(prob>=threshold)&v
 dst=Path(args.output);dst.parent.mkdir(parents=True,exist_ok=True)
 Image.fromarray(mask.astype('uint8')*255).save(dst)
 if args.probability:np.save(args.probability,np.where(v,prob,np.nan))
 report=dict(image_sha256=imgsha,readout=method,threshold=threshold,valid_pixels=int(v.sum()),positive_pixels=int(mask.sum()),mask_sha256=digest(dst),checkpoint_sha256=digest(ck))
 print(json.dumps(report,indent=2));return mask
def parser():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['config','image','output']:p.add_argument('--'+name,required=True)
 for name in ['models-dir','valid','method','probability','coarse-cache','fine-cache']:p.add_argument('--'+name)
 return p
if __name__=='__main__':run(parser().parse_args())

