from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'
FIG=ROOT/'outputs'
FIG.mkdir(exist_ok=True)
PILOT=['狐尾藻','飞机草','刺萼龙葵','加拿大一枝黄花']
def read(path): return json.loads(path.read_text('utf-8-sig'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager,rc_context
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
from PIL import Image
import cv2,numpy as np,pandas as pd
for n in ('times.ttf','simsun.ttc'):
 font_path = Path('C:/Windows/Fonts') / n
 if font_path.exists(): font_manager.fontManager.addfont(str(font_path))
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':8.4,'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.55,'text.color':'#202020','axes.labelcolor':'#202020','xtick.color':'#202020','ytick.color':'#202020','legend.frameon':False,'savefig.facecolor':'white','svg.hashsalt':'IAP-20261126'})
PAL={'随机选择':('#777777','--','o'),'预测熵':('#A36636',':','s'),'全图与局部分歧':('#44776A','-.','^'),'区域风险':('#315D88','-','D')}
def axes_style(ax):
 ax.spines[['top','right']].set_visible(False);ax.tick_params(length=2.7,width=.55,pad=2);ax.grid(axis='y',color='#E0E1DF',lw=.48,zorder=0);ax.set_axisbelow(True)
def save(fig,n):
 for ext in ['svg','pdf','png']:fig.savefig(FIG/(n+'.'+ext),dpi=350,facecolor='white')
 with rc_context({'svg.fonttype':'path'}):fig.savefig(FIG/(n+'_Word.svg'),dpi=350)
 plt.close(fig)
def symbol_legend(fig):
 handles=[Line2D([0],[0],c=c,ls=ls,marker=mark,ms=3.5,lw=1.05,mfc='white') for c,ls,mark in PAL.values()]
 fig.legend(handles,list(PAL),loc='upper center',bbox_to_anchor=(.53,.998),ncol=4,columnspacing=1.1,handlelength=2.35,fontsize=8)
def curves(data,role,num):
 fig,axes=plt.subplots(2,2,figsize=(155/25.4,105/25.4))
 fig.subplots_adjust(left=.115,right=.98,bottom=.14,top=.83,hspace=.40,wspace=.25)
 for ax,sp in zip(axes.flat,PILOT):
  axes_style(ax);z=data[(data.集合==role)&(data.物种==sp)&(data.名义预算<=30)]
  for arm,(col,ls,mark) in PAL.items():
   t=z[z.方法==arm].sort_values('名义预算');x=t.区域比例.to_numpy();y=t.IoU.to_numpy()
   if arm=='随机选择':
    sd=t.IoU_SD.to_numpy();ax.errorbar(x,y,yerr=sd,color=col,capsize=2.0,elinewidth=.65,fmt='none',zorder=1)
   ax.plot(x,y,color=col,ls=ls,marker=mark,mfc='white',mew=.72,ms=3.8,lw=1.1,clip_on=False)
  ax.set_title(sp,fontsize=9,pad=3);ax.set(xlim=(-.55,30.9),ylim=(73,100.7),xticks=[0,5,10,15,20,25,30],yticks=[75,80,85,90,95,100])
 for ax in axes[0,:]:ax.tick_params(labelbottom=False)
 for ax in axes[:,1]:ax.tick_params(labelleft=False)
 fig.text(.017,.49,'标注 IoU（%）',ha='center',va='center',rotation='vertical',fontsize=9)
 fig.text(.54,.042,'实际选中区域占候选区域的比例（%）',ha='center',fontsize=9)
 symbol_legend(fig);save(fig,num)
def targets(data):
 fig,axes=plt.subplots(2,2,figsize=(155/25.4,108/25.4));fig.subplots_adjust(left=.12,right=.98,bottom=.14,top=.835,hspace=.48,wspace=.22)
 for ax,sp in zip(axes.flat,PILOT):
  axes_style(ax);ax.grid(False);ax.axvline(30,color='#929292',lw=.7,ls=(0,(2,3)),zorder=0);z=data[(data.物种==sp)&(data.集合=='训练')]
  for j,(arm,(c,ls,m)) in enumerate(PAL.items()):
   df=z[z.方法==arm].sort_values('目标IoU');y=np.array([2,1,0])+(1.5-j)*.155;x=df.首次区域比例
   ax.plot(x,y,ls='none',marker=m,ms=4.3,mfc='white',mec=c,mew=.96,zorder=3)
   if arm=='随机选择':ax.errorbar(x,y,xerr=df.首次区域比例_SD,fmt='none',ecolor=c,capsize=2.0,elinewidth=.7)
  ax.set_title(sp,fontsize=9,pad=4);ax.set(xlim=(-2.5,100),ylim=(-.38,2.4),xticks=[0,20,40,60,80,100],yticks=[2,1,0],yticklabels=['85','90','95']);ax.grid(axis='y',color='#e1e1e1',lw=.55)
 fig.text(.019,.495,'目标 IoU（%）',va='center',rotation='vertical',fontsize=9);fig.text(.545,.035,'首次达到目标所需的候选区域比例（%）',ha='center',fontsize=9)
 handles=[Line2D([0],[0],ls='none',marker=m,mec=c,mfc='white',ms=4.5) for c,ls,m in PAL.values()]
 fig.legend(handles,list(PAL),loc='upper center',ncol=4,fontsize=8,columnspacing=1.1,bbox_to_anchor=(.53,.997),handlelength=1.4)
 save(fig,'图4-7')
def ten(data):
 species=['互花米草','凤眼莲','薇甘菊','飞机草','刺萼龙葵','长刺蒺藜草','加拿大一枝黄花','反枝苋','狐尾藻','田菁']
 fig,axes=plt.subplots(1,2,figsize=(155/25.4,91/25.4));fig.subplots_adjust(left=.19,right=.985,bottom=.16,top=.845,wspace=.22)
 for j,(ax,m) in enumerate(zip(axes,['GLF-PA','DINOv3'])):
  z=data[data.方法==m].set_index('物种').loc[species];y=np.arange(len(species))
  a=ax.barh(y-.18,z.漏标占有效地面面积_pct,height=.32,color='#50819C',edgecolor='#334955',lw=.5,label='漏标');b=ax.barh(y+.18,z.误标占有效地面面积_pct,height=.32,color='#E4CAB0',edgecolor='#755437',hatch='///',lw=.5,label='误标')
  ax.set_yticks(y,labels=species if j==0 else ['']*len(species));ax.invert_yaxis();ax.set(xlim=(0,13),xticks=[0,3,6,9,12]);ax.set_axisbelow(True);ax.grid(axis='x',lw=.5,color='#dedede');ax.tick_params(length=2.3,pad=2)
  ax.spines[['top','right']].set_visible(False);ax.set_title(m,fontsize=9,pad=4)
 fig.legend([a,b],['漏标','误标'],ncol=2,loc='upper center',bbox_to_anchor=(.55,1.015),fontsize=8.7)
 fig.text(.58,.035,'占该物种有效地面面积的比例（%）',ha='center',fontsize=9);save(fig,'图4-8')
def cases():
 folder=ROOT/'案例原件';examples=read(folder/'图4-9定位与来源.json');f=plt.figure(figsize=(155/25.4,129/25.4));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,155),ylim=(129,0),aspect='equal');ax.axis('off')
 def text(x,y,t,sz=8):ax.text(x,y,t,ha='center',va='center',fontsize=sz)
 def image(x,y,w,rgb):ax.imshow(rgb,extent=[x,x+w,y+w,y],interpolation='antialiased');ax.add_patch(Rectangle((x,y),w,w,fill=False,edgecolor='#656565',lw=.35,zorder=2))
 def lines(x,y,w,msk):
  cs,_=cv2.findContours(msk.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE);arr=[]
  for p in cs:
   v=p[:,0,:]
   if len(v)>=2:arr.append(np.vstack((v,v[:1]))*w/msk.shape[0]+[x,y])
  for color,lw in [('#2b302c',1.05),('#fff1a8',.53)]:ax.add_collection(LineCollection(arr,colors=color,linewidths=lw,zorder=4))
 xs=[17.8,45.3,72.8,100.3,127.8];w=23.9
 for x,t in zip(xs,['原始影像','初始预标注','入选审核区','模拟修订','人工审核']):text(x+w/2,3.2,t)
 for j,r in enumerate(examples):
  folder1=folder/r['目录'];rgb=np.asarray(Image.open(folder1/'RGB.png').convert('RGB'));v=np.asarray(Image.open(folder1/'有效区.png'))>0
  y=7+j*30.1
  text(8.3,y+8,('加拿大\n一枝黄花' if j==3 else r['植物']),7.7);text(8.3,y+16.4,r['样例号'],7.5)
  for x in xs:image(x,y,w,rgb)
  for k,nm in [(1,'预标注'),(3,'模拟修订'),(4,'人工审核')]:lines(xs[k],y,w,(np.asarray(Image.open(folder1/(nm+'.png')))>0)&v)
  for b in r['入选区域']:
   xx=xs[2]+w*b['x']/rgb.shape[1];yy=y+w*b['y']/rgb.shape[0];size=w*256/rgb.shape[1]
   for col,lw in [('#26322a',1.45),('#fff2af',.75)]:ax.add_patch(Rectangle((xx,yy),size,size,fill=False,edgecolor=col,lw=lw,zorder=6))
  for k,val in [(1,r['前IoU']),(3,r['后IoU'])]:text(xs[k]+w/2,y+w+2.8,f'{val:.2f}%',7.2)
  text(xs[2]+w/2,y+w+2.8,str(len(r['入选区域']))+' 区',7.2)
 save(f,'图4-9')
if __name__=='__main__':
 z=pd.read_csv(OUT/'预算质量.csv');curves(z,'训练','图4-6');curves(z,'开发','图B-5');targets(pd.read_csv(OUT/'首次达标统计.csv'));ten(pd.read_csv(OUT/'十物种修订需求.csv'));cases()
