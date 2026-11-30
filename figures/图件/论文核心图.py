"""论文图3-1和图4-1至4-3。物理坐标为毫米，实测数据来自上一版源件。"""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'既有源';sys.path.insert(0,str(BASE))
import 方法与评价图 as M
from 方法与评价图 import *
from 影像图版 import read,records,outlines
from matplotlib import patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import hashlib
M.OUT=HERE
def windows(a,x,y,w):
 # Four identical 640-pixel footprints on the complete 1024-pixel tile.
 for j,(l,t) in enumerate([(0,0),(384,0),(0,384),(384,384)]):
  u=x+w*l/1024;v=y+w*t/1024;s=w*640/1024
  color=['#ffe3a4','#c1edfa','#f5cdcc','#ded4f6'][j]
  # Offset at most 0.12 mm inward for the frame stroke only; corners are original coordinates.
  pt=Rectangle((u,v),s,s,fill=False,ec=color,lw=.83,ls=['-','--','-.',':'][j],zorder=5)
  pt.set_path_effects([pe.Stroke(linewidth=1.53,foreground='#252728'),pe.Normal()]);a.add_patch(pt)
  dx=2.1 if l==0 else s-2.1;dy=2.1 if t==0 else s-2.1
  a.add_patch(Circle((u+dx,v+dy),1.34,facecolor='#fffdfa',edgecolor='#414141',linewidth=.4,zorder=6));txt(a,u+dx,v+dy,str(j+1),6.65)
def encode(a,x,y,w,h):
 for k in [1.3,.65,0]:
  ps=[(x+k,y-k),(x+w+k,y+2.1-k),(x+w+k,y+h-2.1-k),(x+k,y+h-k)]
  a.add_patch(Polygon(ps,facecolor='#dee9ed' if k==0 else '#b9ccd2',edgecolor='#4c6670',linewidth=.52,zorder=3))
 txt(a,x+w/2,y+h/2-2.8,'DINOv3',8.8);txt(a,x+w/2,y+h/2+2.7,'ViT-L/16',8.0)
def weights(a,x,y,w,h):
 rect(a,x,y,w,h,'#f8f5ee','#85765b',.65,zorder=2)
 txt(a,x+w/2,y+3.0,'预测头 θ',8.4)
 rule(a,x+1.7,y+5.9,x+w-1.7,y+5.9,'#b1a58f')
 for row,n in [(10.0,1),(18.2,2)]:
  yy=y+row;txt(a,x+1.5,yy,'线性' if n==1 else '两层',7.1,'left')
  rect(a,x+8.1,yy-2.1,8.1,4.2,'#e2e5df','#8b9389',.43);txt(a,x+12.15,yy,'1,024',7.05)
  if n==2:
   arrow(a,[(x+16.6,yy),(x+19.5,yy)],size=4.5)
   rect(a,x+19.8,yy-2.1,6.4,4.2,'#dbcfae','#93825a',.46);txt(a,x+23,yy,'128',7.2)
   start=x+26.6
  else:start=x+16.6
  arrow(a,[(start,yy),(x+30.3,yy)],size=4.5)
  rect(a,x+30.5,yy-2.1,4.2,4.2,'#e6eae3','#7c8879',.43);txt(a,x+32.6,yy,'1',7.3)
 rule(a,x+1.7,y+14,x+w-1.7,y+14,'#c6baa2',':',.45)
 txt(a,x+23,y+23.5,'GELU · Dropout2d',7.25)
def architecture():
 f,a=canvas(143)
 txt(a,1.4,3.0,'（a）支持影像上的预测头训练',9.2,'left')
 # Whole image and overlapping crops both enter the encoder as separate views.
 pic(a,2.1,12.4,25.2,25.2,D['S'],interp='antialiased');windows(a,2.1,12.4,25.2)
 txt(a,14.7,9.0,'支持图 117-002',7.9);txt(a,14.7,41.1,'全图及四个局部窗口',7.5)
 arrow(a,[(27.5,24.8),(35.4,24.8)]);encode(a,36,17,22,16);txt(a,47.4,37.8,'编码器冻结',7.8)
 arrow(a,[(59.5,24.8),(65.1,24.8)])
 for off in (2.1,1.05):rect(a,65.4+off,17.1-off,15,15,'#dfe6e3','#71817b',.5)
 feat=D['F'];pic(a,65.4,17.1,15,15,feat,True,float(feat.min()),float(feat.max()))
 txt(a,73.5,37.8,'37 × 37 个位置',7.5);txt(a,73.5,42.1,'每位置 1,024 维',7.25)
 arrow(a,[(82.8,24.8),(87.7,24.8)])
 weights(a,88.0,12.4,37.2,26.1)
 txt(a,106.6,8.6,'支持图特征标准化',7.55)
 arrow(a,[(125.4,24.8),(141,24.8),(141,47.0)])
 txt(a,142.2,16.5,'逐位置分数',7.65);txt(a,142.2,20.4,'37 × 37',7.35)
 txt(a,142.7,36.5,'插值至',7.1,'left');txt(a,142.7,40.1,'148 × 148',6.8,'left')
 # The target and logits join only at the loss, the dashed return updates the head.
 pic(a,2.1,48.7,17.6,17.6,D['Sm'],True,0,1);txt(a,11.0,69.6,'人工审核掩膜',7.6)
 arrow(a,[(19.8,57.3),(43.4,57.3)]);txt(a,31.6,53.4,'同窗面积平均',7.5)
 target=D['target'];x0,y0,x1,y1=D['target_window'];pic(a,43.8,48.7,17.6,17.6,target[y0:y1,x0:x1],True,0,1)
 txt(a,52.6,69.6,'覆盖比例（局部）',7.7)
 rule(a,61.6,57.3,78.5,57.3);arrow(a,[(81.5,57.3),(126,57.3)])
 txt(a,103.3,53.75,'有效位置的标注覆盖比例',7.55)
 rect(a,126.3,47.4,27.3,15.8,'#e6efea','#678475',.63)
 txt(a,139.9,52,'训练损失',8.2);txt(a,139.9,58.1,'交叉熵＋λ软Dice',7.6)
 arrow(a,[(129.5,47.25),(129.5,42.8),(117.5,42.8),(117.5,38.9)],'--','#596963',6.5)
 # One named weight transfer crosses the target line at a small break.
 arrow(a,[(93.5,38.95),(93.5,45.6),(80,45.6),(80,75.7),(48,75.7),(48,97.8)],'--','#526f76',7.8)
 txt(a,65.4,73.2,'沿用已训练的 θ',7.65)
 rule(a,1.7,78.8,43.4,78.8,'#adb1b2');rule(a,51.9,78.8,153.2,78.8,'#adb1b2')
 txt(a,1.4,83.8,'（b）在原图坐标生成预标注',9.2,'left')
 pic(a,2.1,96.5,21,21,D['Q'],interp='antialiased');windows(a,2.1,96.5,21)
 txt(a,12.6,121,'待标注图 117-001',7.7)
 arrow(a,[(23.4,107),(30.6,107)])
 rect(a,30.9,98.2,29.3,17.5,'#e1ebee','#59747d',.64);txt(a,45.6,103.0,'同一编码器',8.1);txt(a,45.6,109.6,'与预测头 θ',8.1)
 # Branches below refer to full-frame probability and overlap-weighted local mosaic.
 prob=[D[k].astype('float32') for k in ['global_probability','local_probability']]
 arrow(a,[(60.5,107),(63,107),(63,96),(69.7,96)]);arrow(a,[(63,107),(63,123.3),(69.7,123.3)])
 for y,arr,label in [(88.5,prob[0],'全图概率'),(115.8,prob[1],'局部加权拼接')]:
  pic(a,70,y,15,15,arr,True,0,1);txt(a,77.5,y+18.5,label,7.7)
 arrow(a,[(85.2,96),(89,96),(95.4,106.8)]);arrow(a,[(85.2,123.3),(89,123.3),(95.4,112.5)])
 fusion=(prob[0]+prob[1])/2;pic(a,95.8,100.4,18,18,fusion,True,0,1);txt(a,104.8,122.1,'等权融合概率',7.7)
 arrow(a,[(114.1,109.4),(131.2,109.4)])
 txt(a,122.7,100.7,'P ≥ 0.5',7.8);txt(a,122.7,104.9,'有效区内',7.2)
 txt(a,122.7,114.2,'四邻接斑块',7.2);txt(a,122.7,118.4,'≥ 256 像素',7.3)
 pic(a,131.5,99.0,21,21,D['Q'],interp='antialiased');outlines(a,D['Y']>0,131.5,99,21,21,'#fff4c9',.66,'#29312f')
 txt(a,142,123.5,'预标注轮廓',7.8)
 # Verify the figure's terminal mask and save audit of the rendered arrays.
 n,lab,st,_=cv2.connectedComponentsWithStats(((fusion>=.5)&D['V'].astype(bool)).astype('uint8'),connectivity=4)
 keep=st[:,cv2.CC_STAT_AREA]>=256;keep[0]=False
 delta=int(np.count_nonzero(keep[lab]!=(D['Y']>0)))
 (HERE/'图3-1_图源核对.json').write_text(json.dumps(dict(source='既有源/数据/aligned.npz',sha256=hashlib.sha256((DATA/'aligned.npz').read_bytes()).hexdigest(),support='117-002',query='117-001',feature_channel_shape=list(feat.shape),coverage_crop=[int(v) for v in [x0,y0,x1,y1]],physical_mm=[155,143],final_mask_mismatched_pixels=delta),ensure_ascii=False,indent=2),'utf8')
 save(f,'图3-1')
def paired_actual():
 f,a=canvas(56)
 txt(a,2,3,'配对训练',8.8,'left');txt(a,74,3,'同一开发图的两次评价',8.8,'left')
 pic(a,2,17,16,16,D['train'],interp='antialiased');txt(a,10,36.3,'同一训练图',7.7);txt(a,10,40.4,'117-005',7.5)
 rule(a,70,3,70,53,'#a5a7a7',':',.65)
 pic(a,74,17,16,16,D['dev'],interp='antialiased');txt(a,82,36.3,'开发图',7.7);txt(a,82,40.4,'117-006',7.5)
 for j,(label,mask,pred) in enumerate((('人工标签','trainH','A'),('算法标签','trainT','B'))):
  y=7+j*26;cy=y+6.5
  arrow(a,[(18,25),(21,25),(21,cy),(24.8,cy)]);pic(a,25,y,13,13,D[mask],True,0,1);txt(a,31.5,y+16.1,label,7.6)
  arrow(a,[(38.2,cy),(43,cy)]);block(a,43.4,y+2,22,9,label+'训练',fs=8.2)
  arrow(a,[(90,25),(93,25),(93,cy),(96.8,cy)]);pic(a,97,y,13,13,D[pred],True,0,1)
  txt(a,103.5,y+16.55,'该组预测',7.4)
  yy=26+j*17;arrow(a,[(110.2,cy),(112.8,cy),(112.8,yy),(115.7,yy)])
  for c,ref in enumerate(('H','T')):
   v=D['valid'];pp=D[pred]&v;gt=D[ref]&v
   txt(a,124.8+c*18.8,yy,f'{100*(pp&gt).sum()/(pp|gt).sum():.2f}%',8.5)
 for c,(ref,lab) in enumerate((('H','人工标注评价'),('T','算法标注评价'))):
  x=115.4+c*18.8;txt(a,x+9.4,5.7,lab,7.75);pic(a,x+4.35,10,10,10,D[ref],True,0,1)
 for y in (21,34.5,49):rule(a,115.4,y,153,y)
 save(f,'图4-1')
def score(pred,ref,v):
 return 100*np.count_nonzero(pred&ref&v)/np.count_nonzero((pred|ref)&v)
def cases():
 rows=records('c4_图4-3同坐标案例');d=DATA/'第四章影像/图4-3两组同坐标原始数组'
 f,a=canvas(73);xs=[14.1,42.3,70.5,98.7,126.9];w=25.8
 for j,title in enumerate(['航拍原图','人工审核轮廓','算法标注轮廓','人工标签训练','算法标签训练']):txt(a,xs[j]+w/2,2.5,title,8.25)
 for i,r in enumerate(rows):
  y=5.6+33*i
  def get(k,mode):return read(d/Path(r[k+'_路径']).name,mode)
  rgb=get('原图','RGB');h,t,p,q,v=[get(k,'L')>0 for k in ['审核','教师','学生A','学生B','有效区']]
  txt(a,6.6,y+10,r['物种'],7.8);txt(a,6.6,y+15,['117-006','024-015'][i],7.35)
  for j,arr in enumerate([rgb,rgb,rgb,p&v,q&v]):
   pic(a,xs[j],y,w,w,arr,j>=3,0 if j>=3 else None,1 if j>=3 else None,interp='nearest' if j>=3 else 'antialiased')
   if j in (1,2):outlines(a,(h if j==1 else t)&v,xs[j],y,w,w,color='#fff6c6',lw=.48,back='#263738')
   if j>=3:
    sc=score(p if j==3 else q,h,v);assert abs(sc-float(r[['人工训练IoU','算法训练IoU'][j-3]]))<1e-8
    txt(a,xs[j]+w/2,y+w+3.35,f'IoU {sc:.2f}%',7.75)
 save(f,'图4-2')
def targets():
 rows=records('c4_图4-4训练监督与裁剪');d=DATA/'第四章影像';f,a=canvas(73)
 xs=[14.1,42.3,70.5,98.7,126.9];w=25.8
 for j,s in enumerate(['原图与取样位置','人工轮廓（局部）','算法轮廓（局部）','人工覆盖比例','算法覆盖比例']):txt(a,xs[j]+w/2,2.6,s,8.15)
 for i,r in enumerate(rows):
  y=5.7+33*i;sp=r['物种'];rgb=read(d/f'图4-4_{sp}_RGB.png','RGB');coords=[int(r[t]) for t in ['x0','y0','x1','y1']];l,t,R,b=coords
  gl,gt,gr,gb=[int(r['损失格'+t]) for t in ['x0','y0','x1','y1']]
  txt(a,6.6,y+10,sp,7.8);txt(a,6.6,y+15,['117-005','025-001'][i],7.35)
  xx,yy,W,H=pic(a,xs[0],y,w,w,rgb,interp='antialiased')
  for lw,col in [(1.9,'#273334'),(.95,'#fff1a5')]:rect(a,xx+W*l/rgb.shape[1],yy+H*t/rgb.shape[0],(R-l)*W/rgb.shape[1],(b-t)*H/rgb.shape[0],'none',col,lw,zorder=4)
  for j,source in enumerate(('H','T')):
   with np.load(d/f'图4-4_{sp}_{source}.npz') as z:
    nm=z['masked_native'][t:b,l:R]>0;grid=z['after_area'][gt:gb,gl:gr]
    assert nm.shape==(96,96) and grid.shape==(30,30)
    k=xs[1+j];pic(a,k,y,w,w,rgb[t:b,l:R],interp='nearest');outlines(a,nm,k,y,w,w,'#fff6c6',.68,'#233638')
    k=xs[3+j];pic(a,k,y,w,w,grid,True,0,1);txt(a,k+w/2,y+w+3.3,f'平均 {100*grid.mean():.1f}%',7.65)
 save(f,'图4-3')
if __name__=='__main__':architecture();paired_actual();cases();targets()
