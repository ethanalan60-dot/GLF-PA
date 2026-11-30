"""在物理毫米坐标上绘图。所有影像、概率、标签与同一数据包绑定。"""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager, rc_context
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from PIL import Image
import cv2
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'导出图';OUT.mkdir(exist_ok=True)
DATA=ROOT/'数据';D=np.load(DATA/'aligned.npz')
for fn in ['times.ttf','simsun.ttc']:
 font_path = Path('C:/Windows/Fonts') / fn
 if font_path.exists(): font_manager.fontManager.addfont(str(font_path))
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':8.6,'text.color':'#222222',
 'axes.edgecolor':'#555555','axes.labelcolor':'#222222','xtick.color':'#222222','ytick.color':'#222222',
 'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.55,'savefig.facecolor':'white'})
BLUE='#356486';GOLD='#AE7138';GREEN='#528174';PLUM='#846583';INK='#292929'
def save(f,key):
 for ext in ['svg','pdf','png']:f.savefig(OUT/(key+'.'+ext),dpi=370,facecolor='white')
 with rc_context({'svg.fonttype':'path'}):f.savefig(OUT/(key+'_Word.svg'),dpi=370)
 plt.close(f)
def canvas(h):
 f=plt.figure(figsize=(155/25.4,h/25.4));a=f.add_axes([0,0,1,1],xlim=(0,155),ylim=(h,0));a.axis('off');a.set_aspect('equal')
 return f,a
def txt(a,x,y,s,size=8.3,ha='center',**kw):
 a.text(x,y,s,fontsize=size,ha=ha,va='center',linespacing=1.10,zorder=7,**kw)
def rect(a,x,y,w,h,fc='white',ec='#494949',lw=.65,**kw):a.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,**kw))
def block(a,x,y,w,h,s,fill='#F2F4F5',fs=8.2):
 rect(a,x,y,w,h,fill);txt(a,x+w/2,y+h/2,s,fs)
def arrow(a,pts,ls='-',color='#414141',size=7.5):
 for p,q in zip(pts[:-2],pts[1:-1]):a.plot([p[0],q[0]],[p[1],q[1]],color=color,lw=.74,ls=ls,solid_capstyle='butt',zorder=4)
 a.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=size,linewidth=.74,color=color,shrinkA=0,shrinkB=0,linestyle=ls,zorder=5))
def rule(a,x,y,X,Y,color='#9ca1a2',ls='-',lw=.5):a.plot([x,X],[y,Y],lw=lw,ls=ls,c=color,zorder=4)
def pic(a,x,y,w,h,arr,gray=False,vmin=None,vmax=None,frame=True,interp='nearest'):
 hh,ww=arr.shape[:2];scale=min(w/ww,h/hh);W,H=scale*ww,scale*hh;x+=(w-W)/2;y+=(h-H)/2
 a.imshow(arr,extent=(x,x+W,y+H,y),aspect='equal',cmap='gray' if gray else None,vmin=vmin,vmax=vmax,interpolation=interp,zorder=2)
 if frame:rect(a,x,y,W,H,'none','#8A8A8A',.45,zorder=3)
 return x,y,W,H
def overlay(rgb,mask):
 rgb=rgb.copy();cc,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
 cv2.drawContours(rgb,cc,-1,(18,18,18),6);cv2.drawContours(rgb,cc,-1,(249,247,235),3);return rgb
def corners(a,x,y,w,rgb):
 tile=w/2-.32
 for j,(i,k) in enumerate(((0,0),(0,384),(384,0),(384,384))):pic(a,x+(j%2)*(tile+.64),y+(j//2)*(tile+.64),tile,tile,rgb[i:i+640,k:k+640],interp='antialiased')
def architecture():
 f,a=canvas(113)
 txt(a,2,3,'（a）利用支持图训练预测头',8.8,'left')
 # Two geometrical scales share a frozen encoder. The front tensor sheet shows a real feature channel.
 pic(a,2,14,18,18,D['S'],interp='antialiased');txt(a,11,35,'支持图 117-002',7.5)
 rule(a,20,23,23,23);arrow(a,[(23,23),(23,14),(28,14)]);arrow(a,[(23,23),(23,32),(28,32)])
 pic(a,28,7,14,14,D['S'],interp='antialiased');corners(a,28,25,14,D['S']);txt(a,35,22.8,'整图',7.1);txt(a,35,42.1,'四个局部窗口',7.3)
 arrow(a,[(42,14),(45,14),(45,18),(49,18)]);arrow(a,[(42,32),(45,32),(45,27),(49,27)])
 block(a,49,14,24,17,'冻结 DINOv3\nViT-L/16');txt(a,61,34.5,'各视图 592 × 592',7.2)
 arrow(a,[(73,22.6),(78,22.6)])
 for off,e in ((2.2,'#b5b8b9'),(1.1,'#a5a9aa')):rect(a,78+off,15.5-off,14,14,'#e7ebec',e)
 feat=D['F'];pic(a,78,15.5,14,14,feat,True,float(feat.min()),float(feat.max()))
 txt(a,85.6,33.3,'37 × 37 × 1,024',7.1);txt(a,85.6,37.0,'空间特征',7.5)
 arrow(a,[(94.5,22.6),(99,22.6)])
 rect(a,99,9,30,26,'#f6f7f7');txt(a,114,13,'特征标准化',8.0)
 rule(a,101,16,127,16);txt(a,114,20.3,'线性　1,024 → 1',7.5);txt(a,114,26.0,'两层　1,024 → 128 → 1',7.2);txt(a,114,31.5,'逐位置输出分数',7.4)
 arrow(a,[(129,22),(137,22),(137,46)]);txt(a,146,31.7,'插值至\n148 × 148',7.1)
 pic(a,2,43,14,14,D['Sm'],True,0,1);txt(a,9.3,60.2,'人工掩膜',7.4)
 arrow(a,[(16,50),(24,50)]);block(a,24,45,29,10,'同窗口面积平均')
 arrow(a,[(53,50),(59,50)])
 x0,y0,x1,y1=D['target_window'];pic(a,59,43,14,14,D['target'][y0:y1,x0:x1],True,0,1)
 txt(a,68,60.0,'覆盖比例（局部）',7.4)
 arrow(a,[(73.5,50),(129,50)]);txt(a,97,53.0,'有效网格',7.5)
 block(a,129,46,23,10,'训练损失\n交叉熵＋λ软Dice',fs=7.2)
 arrow(a,[(133.5,46),(133.5,41),(114,41),(114,35)],'--');txt(a,114.5,44.3,'仅更新预测头',7.3)
 rule(a,2,64,153,64)
 txt(a,2,68.0,'（b）在原图坐标生成预标注',8.8,'left')
 pic(a,2,83,17,17,D['Q'],interp='antialiased');txt(a,10.6,103.3,'待标注切片',7.6);txt(a,10.6,106.8,'117-001',7.5)
 arrow(a,[(19,91.5),(22,91.5),(22,80),(26,80)]);arrow(a,[(22,91.5),(22,100),(26,100)])
 pic(a,26,74,13,13,D['Q'],interp='antialiased');corners(a,26,94,13,D['Q'])
 txt(a,32.5,90,'整图',7.3);txt(a,32.5,110,'局部窗口',7.3)
 arrow(a,[(39,80),(42,80),(42,86),(45,86)]);arrow(a,[(39,100),(42,100),(42,96),(45,96)])
 block(a,45,81.5,24,19.5,'同一编码器\n与预测头',fs=8.0)
 arrow(a,[(69,91),(72,91),(72,80),(76,80)]);arrow(a,[(72,91),(72,100),(76,100)])
 pg=D['global_probability'].astype('float32');pl=D['local_probability'].astype('float32')
 for y,img,lab in [(73.5,pg,'整图概率'),(94,pl,'局部加权回拼')]:
  pic(a,76,y,13,13,img,True,0,1);txt(a,82.5,y+16,lab,7.3)
 arrow(a,[(89,80),(95,80),(95,88),(104,88)]);arrow(a,[(89,100),(95,100),(95,95),(104,95)])
 pic(a,104,82.5,17,17,(pg+pl)/2,True,0,1);txt(a,112.5,103.0,'等权融合概率',7.6)
 arrow(a,[(121,91),(133,91)]);txt(a,127,86.7,'0.5',7.6)
 pic(a,133,81.5,19,19,overlay(D['Q'],D['Y']),interp='antialiased');txt(a,142.4,104,'预标注轮廓',7.6)
 save(f,'图3-1')
def paired():
 f,a=canvas(56)
 txt(a,2,3,'配对训练',8.7,'left')
 pic(a,2,17,16,16,D['train'],interp='antialiased');txt(a,10,36.2,'同一训练图',7.6);txt(a,10,40.1,'117-005',7.4)
 for y,key,t in [(7,'trainH','人工标签'),(33,'trainT','算法标签')]:
  end=y+6.5;arrow(a,[(18,25),(21,25),(21,end),(25,end)]);pic(a,25,y,13,13,D[key],True,0,1);txt(a,31.5,y+16,t,7.6)
  arrow(a,[(38,end),(43,end)]);block(a,43,y+2,22,9,'训练学生 '+('A' if key=='trainH' else 'B'),fs=8.1)
 rule(a,70,3,70,53,'#a5a7a7',':',.65)
 txt(a,74,3,'同一开发图的两次评价',8.7,'left')
 pic(a,74,17,16,16,D['dev'],interp='antialiased');txt(a,82,36.3,'开发图',7.6);txt(a,82,40,'117-006',7.4)
 for y,key,lab in [(7,'A','学生 A'),(33,'B','学生 B')]:
  end=y+6.5;arrow(a,[(90,25),(93,25),(93,end),(97,end)]);pic(a,97,y,13,13,D[key],True,0,1);txt(a,103.5,y+16,lab+'预测',7.5)
 # Four numbers recomputed on identical masks; two columns independently change only the reference.
 x0,x1,x2=115,134.4,153;txt(a,(x0+x1)/2,6,'人工参照',8);txt(a,(x1+x2)/2,6,'算法参照',8)
 for col,key in enumerate(('H','T')):
  x=(x0,x1)[col];pic(a,x+4.6,10,10,10,D[key],True,0,1)
 for j,key in enumerate(('A','B')):
  y=26+j*17
  arrow(a,[(110,13.5+j*26),(112,13.5+j*26),(112,y),(115,y)])
  for c,ref in enumerate(('H','T')):
   pred=D[key]&D['valid'];gt=D[ref]&D['valid'];iou=(pred&gt).sum()/(pred|gt).sum();txt(a,(x0+x1)/2+c*(x2-x0)/2,y,f'{100*iou:.2f}%',8.5)
 for y in (21,34.5,49):rule(a,115,y,153,y)
 save(f,'图4-1')
def regions():
 f,a=canvas(50)
 txt(a,2,3,'（a）用已有支持图估计两类错误',8.5,'left')
 block(a,2,8,32,9,'支持图四折留出');arrow(a,[(34,12.5),(42,12.5)])
 block(a,42,8,38,9,'预测特征与实际错分');arrow(a,[(80,12.5),(88,12.5)])
 block(a,88,8,32,9,'漏检、误圈回归')
 rule(a,2,21,153,21)
 txt(a,2,25.5,'（b）在候选影像上选区',8.5,'left')
 pic(a,2,30,15,15,D['risk'],interp='antialiased');txt(a,9.4,47.8,'117-022',7.0)
 arrow(a,[(17,37.5),(25,37.5)]);block(a,25,32,31,11,'核心区域特征')
 arrow(a,[(56,37.5),(65,37.5)]);block(a,65,32,31,11,'预计错分像素数')
 arrow(a,[(104,17),(104,28),(80.5,28),(80.5,32)],'--')
 arrow(a,[(96,37.5),(103,37.5)]);block(a,103,32,27,11,'排序与选区')
 arrow(a,[(130,37.5),(136,37.5)]);pic(a,136,29,17,17,D['risk'],interp='antialiased')
 for box in D['roi']:
  x,y,w,h=map(int,box);rect(a,136+x*17/1024,29+y*17/1024,w*17/1024,h*17/1024,'none','black',1.25,zorder=3.5);rect(a,136+x*17/1024,29+y*17/1024,w*17/1024,h*17/1024,'none','white',.7,zorder=4)
 save(f,'图4-4')
if __name__=='__main__':architecture();paired();regions()
