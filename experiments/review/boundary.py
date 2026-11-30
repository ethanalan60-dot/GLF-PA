from pathlib import Path
import numpy as np,pandas as pd,cv2
from PIL import Image
W=Path(__file__).resolve().parent;D=W.parent/'risk/data'
def binary(p):
 with Image.open(p) as im:return np.array(im.convert('L'))>0
R=pd.read_csv(D/'候选区域与冻结分数.csv');Y=pd.read_csv(W.parents[1]/'dataset/manifest.csv').set_index('id');G=pd.read_csv(D/'区域评分像素.csv').set_index('ROI_id');I=pd.read_csv(D/'初始逐图.csv');Q=pd.read_csv(D/'全部队列.csv.gz')
cv2.setNumThreads(1);counts=[];kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
for i,g in R.groupby('image_id'):
 r=Y.loc[i];y=binary(W.parents[1]/'dataset'/r['mask']);v=binary(W.parents[1]/'dataset'/r['valid'])
 er=cv2.erode(y.astype(np.uint8),kernel,borderType=cv2.BORDER_REPLICATE)>0;di=cv2.dilate(y.astype(np.uint8),kernel,borderType=cv2.BORDER_REPLICATE)>0
 for row in g.itertuples():
  sl=np.s_[row.y:row.y+256,row.x:row.x+256];a=int(((y&~er&v)[sl]).sum());b=int(((di&~y&v)[sl]).sum());counts.append([row.ROI_id,a,b])
C=pd.DataFrame(counts,columns=['ROI_id','eroded_FN','dilated_FP']).set_index('ROI_id')
C.to_csv(W/'boundary_counts.csv')
out=[]
for (role,sp,arm,rep),q in Q.groupby(['集合','物种','方法','重复']):
 ids=q.sort_values('名次').ROI_id;g=G.loc[ids];cc=C.loc[ids];tp,fp,fn=I[(I['集合']==role)&(I['物种']==sp)][['TP','FP','FN']].sum();budget=int(np.ceil(len(ids)*.1))
 for name,exfn,exfp in [('exact',0,0),('erode2',cc.eroded_FN.values,0),('dilate2',0,cc.dilated_FP.values)]:
  df=np.cumsum(g['漏标'].values-exfn);dp=np.cumsum(g['误标'].values-exfp);iou=100*(tp+df)/(tp+fp+fn-dp);hit=np.flatnonzero(iou>=90)
  out.append([role,sp,arm,rep,name,float(iou[budget-1]),0 if 100*tp/(tp+fp+fn)>=90 else int(hit[0])+1 if len(hit) else None])
pd.DataFrame(out,columns=['set','species','method','rep','proxy','iou10','n90']).to_csv(W/'boundary_proxy.csv',index=False,encoding='utf-8-sig')
