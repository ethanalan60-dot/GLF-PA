from common import *
import os,cv2,torch
sys.path.insert(0,str(OLD));import paired
def main(device,group):
 k={'B':4,'C':8}[group];q=get(RUN/'protocol.json');src=OLD/'paired.py';assert sha(src)==q['paired_source_sha']
 torch.set_num_threads(2);cv2.setNumThreads(1);torch.cuda.set_device(device);torch.set_float32_matmul_precision('high');torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 part={'train':q['train'],'test':q['test'],'support':PART[str(k)]['support']};cache={}
 assert binds(group,part['train'])==q['group_label_sha'][group]
 for sd in SEEDS:
  out=runpath(group,sd);state=RUN/('GPU'+str(device)+'.json')
  if not (out/'result.json').exists():
   paired.train(device,MODEL,SP,k,sd,'glf',part,INDEX,cache,out,state,sha(RUN/'protocol.json'))
  r=get(out/'result.json');h=next(x for x in q['existing'] if x['seed']==sd)
  assert (r['initial_sha256'],r['aug_sha256'],r['label_pool_sha256'],r['split_sha256'],r['steps'])==(h['initial'],h['augmentation'],q['group_label_sha'][group],sha(RUN/'protocol.json'),300)
 put(RUN/('GPU'+str(device)+'.json'),dict(status='complete',group=group,seeds=SEEDS))
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
