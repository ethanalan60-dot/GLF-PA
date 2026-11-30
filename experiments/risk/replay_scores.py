"""Replay all region prefixes from published initial counts, ROI errors and sealed queues.
This path uses no external research files, training framework, images or original project.
Usage: python 复算完整前缀.py [数据目录]
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
def run():
 root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'data'
 def read(n):return pd.read_csv(root/n)
 freeze=json.loads((Path(__file__).with_name('queue_manifest.json')).read_text('utf8'))
 assert hashlib.sha256((root/'全部队列.csv.gz').read_bytes()).hexdigest()==freeze['队列SHA256']
 starts=read('初始逐图.csv');err=read('区域评分像素.csv').set_index('ROI_id');q=read('全部队列.csv.gz')
 scores=read('完整逐步成绩.csv.gz');target=read('首次达标逐次.csv');steps=0
 for (role,sp,mode,rep),z in q.groupby(['集合','物种','方法','重复'],sort=False):
  orig=starts[(starts.集合==role)&(starts.物种==sp)].set_index('图像')
  ordered=err.loc[z.sort_values('名次').ROI_id];assert len(ordered)==len(set(ordered.index))
  s=scores[(scores.集合==role)&(scores.物种==sp)&(scores.方法==mode)&(scores.重复==rep)].sort_values('选区数')
  j=np.arange(len(ordered)+1);assert np.array_equal(s.选区数,j)
  cum=lambda x:np.r_[0,x.to_numpy().cumsum()]
  fn=cum(ordered.漏标);fp=cum(ordered.误标);tp=int(orig.TP.sum())+fn
  fnrem=int(orig.FN.sum())-fn;fprem=int(orig.FP.sum())-fp
  for field,v in [('TP',tp),('FN',fnrem),('FP',fprem),('所选有效像素',cum(ordered.区域有效像素))]:
   assert np.array_equal(s[field],v),field
  def pct(a,b):return 100*a/b
  valid=int(orig.有效像素.sum());land=(orig.有效像素*orig.像元面积).sum()
  area=cum(ordered.区域有效像素*ordered.像元面积)
  net0=(orig.FP-orig.FN)*orig.像元面积
  net=net0.sum()+cum((ordered.漏标-ordered.误标)*ordered.像元面积)
  for k,v in [('IoU',pct(tp,tp+fnrem+fprem)),('Dice',pct(2*tp,2*tp+fprem+fnrem)),('精确率',pct(tp,tp+fprem)),('召回率',pct(tp,tp+fnrem)),('错误捕获率',pct(fp+fn,orig.FP.sum()+orig.FN.sum())),('区域比例',pct(j,len(ordered))),('有效像素占比',pct(cum(ordered.区域有效像素),valid)),('所选地面面积_m2',area),('有效地面面积占比',pct(area,land)),('面积净偏差_m2',net)]:
   assert np.allclose(s[k],v,atol=1e-8,rtol=1e-10,equal_nan=True),k
  per=net0.to_dict();total=np.abs(net0).sum();mae=[total/len(per)]
  for r in ordered.itertuples():
   before=per[r.图像];after=before+(r.漏标-r.误标)*r.像元面积;per[r.图像]=after
   total+=abs(after)-abs(before);mae.append(total/len(per))
  assert np.allclose(s.逐图面积绝对误差_m2,mae,atol=1e-8)
  t=target[(target.集合==role)&(target.物种==sp)&(target.方法==mode)&(target.重复==rep)]
  for r in t.itertuples():
   ix=np.where(100*tp>=r.目标IoU*(tp+fprem+fnrem))[0]
   if len(ix):assert ix[0]==r.首次选区数 and bool(ix[0]<=r.三成上限)==r.三成内达到
   else:assert not r.全队列达到
  steps+=len(s)
 assert steps==len(scores)
 print(f'{steps:,}条逐步成绩和{len(target):,}条首次达标记录均复算通过。')
if __name__=='__main__':run()
