from common import *
import numpy as np
ids=PART['16']['train'];dev=PART['16']['test']
assert len(ids)==len(set(ids))==21 and len(dev)==len(set(dev))==12
assert set(ids)==set.intersection(*[set(PART[str(k)]['train']) for k in (4,8,16)]) and all(set(dev)==set(PART[str(k)]['test']) for k in (4,8,16))
assert not set(ids)&set(dev) and not set(ids+dev)&set(PART['16']['support'])
if (RUN/'protocol.json').exists():raise FileExistsError('Protocol already exists.')
lab={g:binds(g,ids) for g in 'ABCD'};hist=[];pics=[]
for i in ids+dev:
 r=INDEX[i]
 for key in ('image','valid','mask'):
  h=sha(DATA/r[key]);assert h==r[key+'_sha256']
 pics.append({'id':i,'role':'train' if i in ids else 'dev',**{k+'_sha256':r[k+'_sha256'] for k in ('image','valid','mask')}})
for seed in SEEDS:
 rng=np.random.default_rng(seed);ix=rng.integers(len(ids),size=(300,4),dtype=np.int64);photo=rng.uniform(.85,1.15,size=(300,4,3,1,1)).astype('float32');aug=hashlib.sha256(ix.tobytes()+photo.tobytes()).hexdigest()
 init=[]
 for group in 'AD':
  path=oldrun(group,seed);rec=get(path/'result.json')
  assert rec['train']==ids and rec['test']==dev and rec['support']==PART['16']['support'] and rec['split_sha256']==sha(SPLIT)
  assert (rec['model'],rec['species'],rec['K'],rec['seed'],rec['labels'],rec['steps'])==(MODEL,SP,16,seed,'human' if group=='A' else 'glf',300)
  assert rec['label_pool_sha256']==lab[group] and rec['aug_sha256']==aug and rec['checkpoint_sha256']==sha(path/'model.pt')
  assert [c['id'] for c in rec['counts']]==dev and all(c['png_sha256']==sha(path/(c['id']+'.png')) for c in rec['counts'])
  init.append(rec['initial_sha256']);hist.append(dict(group=group,seed=seed,result=str(path/'result.json'),record_sha256=sha(path/'result.json'),weights_sha256=rec['checkpoint_sha256'],initial=init[-1],augmentation=aug,labels=lab[group]))
 assert len(set(init))==1
put(RUN/'protocol.json',dict(species=SP,model=MODEL,train=ids,test=dev,teacher_supports={k:PART[str(k)]['support'] for k in (4,8,16)},groups={'A':'人工审核','B':'GLF-PA K4','C':'GLF-PA K8','D':'GLF-PA K16'},seeds=SEEDS,steps=300,batch_size=4,threshold=.5,minimum_component_pixels=256,connectivity=4,images=pics,group_label_sha=lab,split_sha=sha(SPLIT),paired_source_sha=sha(OLD/'paired.py'),compare_source_sha=sha(EXP.parent/'baselines/compare.py'),existing=hist,analysis='每次训练合并固定12张开发图的有效像素，按人工审核前景计算IoU、Dice、精确率、召回率。按各切片投影像元面积计算预测减审核覆盖面积（m²）、相对误差、面积绝对误差及逐图面积MAE。各组以三次算术平均、样本标准差及全部原值报告。相同种子比较，完整保留四种条件。'))
print('已核对6个模型、72份原始预测、33张影像、各组标签及配对随机序列')
