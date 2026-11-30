from common import *
from PIL import Image
import numpy as np,pandas as pd,cv2
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter
TAB=ROOT.parents[1]/'figures/既有源/数据/底表'
M=pd.read_csv(ROOT.parent/'risk/data/空间与角色索引.csv').set_index('image_id')
def arr(p):
 with Image.open(p) as im:return np.asarray(im.convert('L'))>0
def excel(path,sheets):
 with pd.ExcelWriter(path,engine='openpyxl') as dest:
  for nm,df in sheets.items():
   df.to_excel(dest,sheet_name=nm,index=False);w=dest.sheets[nm];w.freeze_panes='B2';w.auto_filter.ref=w.dimensions
   for col in w.columns:
    cell=col[0];cell.font=Font(name='宋体',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='3E5C65');cell.alignment=Alignment(wrap_text=True,vertical='center')
    w.column_dimensions[get_column_letter(cell.column)].width=min(95,max(12,len(str(cell.value))*1.9,max((len(str(c.value)) for c in col[1:20]),default=1)+1))
def metric(tp,fp,fn):return dict(IoU=100*tp/(tp+fp+fn),Dice=200*tp/(2*tp+fp+fn),精确率=100*tp/max(tp+fp,1),召回率=100*tp/(tp+fn))
if __name__=='__main__':
 q=get(RUN/'protocol.json');ids=q['train'];dev=q['test'];pairrows=[];seeds=[];contract=[];photo_scores=pd.read_csv(TAB/'c4_逐图四格.csv')
 for g in 'ABCD':
  for seed in SEEDS:
   fold=runpath(g,seed);r=get(fold/'result.json');old=next(x for x in q['existing'] if x['seed']==seed and x['group']=='A')
   assert r['initial_sha256']==old['initial'] and r['aug_sha256']==old['augmentation'] and r['label_pool_sha256']==q['group_label_sha'][g]
   assert r['train']==ids and r['test']==dev and r['steps']==300 and r['checkpoint_sha256']==sha(fold/'model.pt')
   assert r['support']==PART[str({'A':16,'B':4,'C':8,'D':16}[g])]['support']
   assert r['split_sha256']==(q['split_sha'] if g in 'AD' else sha(RUN/'protocol.json'))
   contract.append(dict(组=g,随机种子=seed,来源='既有模型' if g in 'AD' else '本轮训练',标签摘要=r['label_pool_sha256'],初始化摘要=r['initial_sha256'],抽样与增强摘要=r['aug_sha256'],权重摘要=r['checkpoint_sha256'],记录路径=str(fold/'result.json')))
   batch=[]
   for rec in r['counts']:
    i=rec['id'];ref=INDEX[i];v=arr(DATA/ref['valid']);h=arr(DATA/ref['mask'])&v;pred=arr(fold/(i+'.png'));assert not (pred&~v).any() and sha(fold/(i+'.png'))==rec['png_sha256']
    tp=int((h&pred).sum());fp=int((~h&pred).sum());fn=int((h&~pred).sum());tn=int(v.sum())-tp-fp-fn;gxy=M.loc[i];area=abs(gxy.gsd_x_m*gxy.gsd_y_m)
    assert (tp,fp,fn,tn)==tuple(rec[c] for c in ('tp','fp','fn','tn'))
    if g in 'AD':
     oldc=photo_scores.query("species==@SP and K==16 and model==@MODEL and seed==@seed and id==@i").iloc[0];pref='human_train_human_ref_' if g=='A' else 'glf_train_human_ref_'
     assert tuple(int(oldc[pref+z]) for z in ['tp','fp','fn','tn'])==(tp,fp,fn,tn)
    hA=h.sum()*area;pA=pred.sum()*area
    batch.append(dict(组=g,种子=seed,图像=i,审核号=Path(ref['image']).name[:3],TP=tp,FP=fp,FN=fn,TN=tn,**metric(tp,fp,fn),审核面积_m2=hA,预测面积_m2=pA,净面积误差_m2=pA-hA,面积绝对误差_m2=abs(pA-hA),相对面积误差_pct=100*(pA-hA)/hA))
   pairrows.extend(batch);t=pd.DataFrame(batch).sum(numeric_only=True);err=t['净面积误差_m2']
   seeds.append(dict(组=g,种子=seed,**metric(t.TP,t.FP,t.FN),审核总面积_m2=t['审核面积_m2'],预测总面积_m2=t['预测面积_m2'],净面积误差_m2=err,总面积绝对误差_m2=abs(err),相对面积误差_pct=100*err/t['审核面积_m2'],逐图面积MAE_m2=t['面积绝对误差_m2']/len(dev)))
 se=pd.DataFrame(seeds);cols=list(se.columns[2:]);avg=se.groupby('组')[cols].mean().reset_index();sd=se.groupby('组')[cols].std().reset_index()
 train=[]
 for i in ids:
  row=INDEX[i];v=arr(DATA/row['valid']);h=arr(labelpath('A',i))&v
  def cc(m,other):
   n,l,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=4);ok=st[1:,4]>=256;hit=np.bincount(l[other],minlength=n)[1:]>0
   return int(ok.sum()),int((ok&~hit).sum()),int(st[1:,4][ok&~hit].sum())
  dist=cv2.distanceTransform(h.astype('uint8'),cv2.DIST_L1,3);bgr=cv2.distanceTransform((~h).astype('uint8'),cv2.DIST_L1,3)
  h320=cv2.resize(h.astype('float32'),(320,320),interpolation=cv2.INTER_AREA)
  vv=cv2.resize(v.astype('float32'),(320,320),interpolation=cv2.INTER_AREA)>=1-1e-6
  for g in 'ABCD':
   p=arr(labelpath(g,i))&v;nh,om,ompx=cc(h,p);np_,orph,orpx=cc(p,h)
   fp=int((p&~h).sum());fn=int((~p&h).sum());tp=int((h&p).sum());p320=cv2.resize(p.astype('float32'),(320,320),interpolation=cv2.INTER_AREA)
   train.append(dict(组=g,图像=i,审核号=Path(row['image']).name[:3],有效像素=int(v.sum()),TP=tp,FP=fp,FN=fn,**metric(tp,fp,fn),算法或人工覆盖率=100*p.sum()/v.sum(),独有背景误圈_pct=100*fp/v.sum(),仅人工前景_pct=100*fn/v.sum(),距审核边界超过8像素的新增面积=int(((p&~h)&(bgr>8)).sum()),距审核边界超过8像素的遗漏面积=int(((~p&h)&(dist>8)).sum()),原审核斑块=nh,本组斑块=np_,完整遗漏斑块=om,完全误圈斑块=orph,完整遗漏像素=ompx,完全误圈像素=orpx,有效格=int(vv.sum()),覆盖差和=np.abs(h320[vv]-p320[vv]).sum(dtype='float64')))
 tr=pd.DataFrame(train);ts=[]
 for g,t in tr.groupby('组'):
  n=t.sum(numeric_only=True)
  ts.append(dict(组=g,覆盖率=100*(n.TP+n.FP)/n['有效像素'],**metric(n.TP,n.FP,n.FN),误圈占有效面积_pct=100*n.FP/n['有效像素'],遗漏占有效面积_pct=100*n.FN/n['有效像素'],斑块数=int(n['本组斑块']),完全遗漏=int(n['完整遗漏斑块']),完全误圈=int(n['完全误圈斑块']),误圈中距边界超过8像素_pct=100*n['距审核边界超过8像素的新增面积']/n.FP if n.FP else None,遗漏中距边界超过8像素_pct=100*n['距审核边界超过8像素的遗漏面积']/n.FN if n.FN else None,网格覆盖差_pp=100*n['覆盖差和']/n['有效格']))
 ts=pd.DataFrame(ts);de=se.merge(se[se.组=='A'],on='种子',suffixes=('','_A'));delta=de[['组','种子']].copy()
 for col in cols:delta[col]=de[col]-de[col+'_A']
 tbls={'组均值':avg,'三次训练样本标准差':sd,'全部12次训练':se,'同种子相对A组的差':delta,'144次逐图评价':pd.DataFrame(pairrows),'21张训练标签形态汇总':ts,'训练标签逐图比较':tr,'配对与复用核查':pd.DataFrame(contract)}
 for nm,da in tbls.items():da.to_csv(RUN/(nm+'.csv'),index=False,encoding='utf-8-sig')
 tbls['说明']=pd.DataFrame({'说明':['A为人工审核；B、C、D为同一21张影像上4、8、16张支持图训练的教师所作标注。原12张开发图和人工审核评价参照固定。','组内先在12张图合并像素后算指标，再在三个种子之间取算术均值。百分点差按同种子相减。SD只反映这三次训练。','面积按各切片米制像元面积换算。净误差为12张预测总面积减审核总面积，均值可正负抵消；逐图面积MAE为逐图绝对误差的算术平均。','斑块按四邻接且至少256个原图像素统计。整斑遗漏或完全误圈指与另一份前景完全无交集的连通区域。面积、网格误差则在全部有效区计算。']})
 excel(RUN/'固定21张_完整成绩与面积误差.xlsx',tbls)
 put(RUN/'completion.json',dict(status='complete',fits_new=6,fits_reused=6,train_n=21,dev_n=12,seed_runs=12,native_predictions_checked=len(pairrows),protocol_sha256=sha(RUN/'protocol.json'),reference='人工审核',groups=avg.to_dict('records')))
 print(avg.round(3).to_string(index=False));print(se[['组','种子','IoU','净面积误差_m2']].round(3).to_string(index=False));print(ts.round(2).to_string(index=False))
