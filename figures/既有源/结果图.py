from 影像图版 import *
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
def axis(ax):
 ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8.1,pad=2,length=2.4);ax.set_axisbelow(True)
def coverage():
 df=pd.DataFrame(records('data_species_masks'));f,(a,b)=plt.subplots(1,2,figsize=(6.10,3.65),sharey=True,gridspec_kw={'width_ratios':[1.17,1]});f.subplots_adjust(left=.185,right=.978,bottom=.223,top=.905,wspace=.18)
 idx=np.arange(len(df));pos=np.zeros(len(df));handles=[]
 for cat,fc,h in zip(('低','中','中高','高'),('#e7edf2','#bfd2de','#86aac0','#4e7895'),('','///','..','xx')):
  xs=df[cat].astype(float).values;a.barh(idx,xs,left=pos,color=fc,hatch=h,edgecolor='#4c5356',lw=.48,height=.65);pos+=xs;handles.append(Patch(facecolor=fc,edgecolor='.3',lw=.5,hatch=h))
 a.set_yticks(idx,df.species);a.invert_yaxis();a.set_xticks([0,40,80,120]);a.set_xlabel('正式切片数（张）',fontsize=8.6)
 individual=pd.DataFrame(records('data_1101_native_masks'));assert len(individual)==1101 and individual.image_id.nunique()==1101
 for j,sp in enumerate(df.species):
  s=individual[individual.species==sp].coverage_pct.astype(float).sort_values().to_numpy();assert len(s)==int(df.iloc[j].images)
  b.scatter(s,j+((np.arange(len(s))*0.61803398875)%1-.5)*.44,s=2.1,c='#8199a6',alpha=.57,lw=0,zorder=2)
 b.hlines(idx,df.q25.astype(float),df.q75.astype(float),lw=2.2,color=BLUE);b.plot(df.coverage_med.astype(float),idx,'o',ms=3,c=INK);b.set(xlim=(0,102),xticks=[0,25,50,75,100]);b.set_xlabel('植被覆盖率（%）',fontsize=8.6)
 for ax,title in [(a,'（a）各覆盖档样本数'),(b,'（b）逐图覆盖率与四分位距')]:
  axis(ax);ax.set_title(title,fontsize=8.7);ax.grid(axis='x',lw=.4,c='.86')
 f.legend(handles,['低（<20%）','中（20%–<50%）','中高（50%–<80%）','高（≥80%）'],loc='lower center',ncol=4,frameon=False,fontsize=7.9,columnspacing=1.0,handlelength=1.3)
 save(f,'图2-5')
def roles():
 df=pd.DataFrame(records('data_role_coordinates'));styles={'K16 支持':(GOLD,'///'),'学生训练':(BLUE,''),'开发评价':(PLUM,'xx'),'其他排除':('#d8dcdc','..')}
 f,axes=plt.subplots(1,3,figsize=(6.10,2.95),gridspec_kw={'width_ratios':[1,1.3,.8]});f.subplots_adjust(left=.095,right=.985,top=.88,bottom=.25,wspace=.3)
 for j,(sp,plot) in enumerate([('飞机草','024'),('飞机草','025'),('狐尾藻','117')]):
  sub=df[(df.species==sp)&(df.plot_id==plot)];ax=axes[j];xs=sub.x0.astype(int)/1024;ys=sub.y0.astype(int)/1024
  for (_,r),x,y in zip(sub.iterrows(),xs,ys):
   fc,h=styles[r.role];ax.add_patch(Rectangle((x,y),1,1,fc=fc,ec='#52575c' if h else 'white',lw=.45,hatch=h))
  ax.set(xlim=(xs.min()-.65,xs.max()+1.65),ylim=(ys.max()+1.45,ys.min()-.6),aspect='equal');axis(ax);ax.set_anchor('N');ax.xaxis.set_major_locator(MaxNLocator(4,integer=True));ax.yaxis.set_major_locator(MaxNLocator(5,integer=True));ax.set_title('（'+chr(97+j)+'）'+sp+' '+plot,fontsize=8.5)
 axes[0].set_ylabel('切片行号');f.text(.55,.135,'切片列号（每格1,024像素）',ha='center',fontsize=8.4)
 f.legend([Patch(facecolor=fc,hatch=h,ec='.3',lw=.4) for fc,h in styles.values()],[k+' '+str((df.role==k).sum())+'张' for k in styles],ncol=4,frameon=False,loc='lower center',fontsize=8.0,columnspacing=.80,handlelength=1.1)
 save(f,'图2-6')
def budget():
 f,(a,b)=plt.subplots(1,2,figsize=(6.10,2.52),gridspec_kw={'width_ratios':[.9,1.2]});f.subplots_adjust(left=.097,right=.966,top=.9,bottom=.30,wspace=.38)
 for ax,title in [(a,'（a）共同评价影像'),(b,'（b）按人工覆盖率分层')]:
  axis(ax);ax.set_title(title,fontsize=8.7);ax.set_xticks([4,8,16]);ax.set_xlim(3,17);ax.set_ylim(60,100);ax.set_yticks([60,70,80,90,100]);ax.grid(axis='y',lw=.45,c='.86');ax.set_xlabel('每物种支持图数（张）',fontsize=8.3)
 a.set_ylabel('宏平均 IoU（%）',fontsize=8.5)
 r=records('c3_共同941张总体');a.plot([int(i['K']) for i in r],[float(i['iou'])*100 for i in r],'-o',c=INK,ms=3.7,lw=1.15)
 rr=records('c3_共同941张覆盖分层')
 for name,c,mark,ls in zip(['低','中','中高','高'],[BLUE,GOLD,GREEN,PLUM],'os^D',['-','--','-.',':']):
  z=[v for v in rr if v['coverage_band']==name];b.plot([int(i['K']) for i in z],[float(i['iou'])*100 for i in z],c=c,marker=mark,ls=ls,ms=3.7,lw=1.1,label=name+'覆盖')
 f.legend(*b.get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=8.3)
 save(f,'图3-3')
def capture():
 rr=pd.DataFrame(records('c4_完整预算捕获'));rr[['budget','error_capture']]=rr[['budget','error_capture']].astype(float)
 f,axes=plt.subplots(2,2,figsize=(6.10,3.88),sharex=True,sharey=True);f.subplots_adjust(left=.106,right=.985,top=.93,bottom=.215,hspace=.38,wspace=.21)
 for i,(sp,ax) in enumerate(zip(['狐尾藻','飞机草','刺萼龙葵','加拿大一枝黄花'],axes.flat)):
  for name,lab,c,mark,ls in [('risk_diverse','风险排序',BLUE,'o','-'),('entropy_diverse','预测熵',GOLD,'s','--'),('gl_disagreement_diverse','视图分歧',GREEN,'^','-.'),('uniform_random','随机',PLUM,'D',':')]:
   sub=rr[(rr.species==sp)&(rr.method==name)].sort_values('budget');ax.plot(sub.budget*100,sub.error_capture*100,c=c,marker=mark,ls=ls,ms=3.3,lw=1.05,label=lab)
  axis(ax);ax.grid(axis='y',c='.86',lw=.4);ax.set_title('（'+chr(97+i)+'）'+sp,fontsize=8.5);ax.set(xlim=(-1,21),ylim=(-2,82),xticks=[0,5,10,20],yticks=[0,20,40,60,80])
  if i%2==0:ax.set_ylabel('错误捕获率（%）',fontsize=8.1)
  if i//2:ax.set_xlabel('选取核心比例（%）',fontsize=8.1)
 f.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=8)
 save(f,'图4-5')
def pixels():
 r=records('metric_图2-7示意坐标');arrs=[np.zeros((5,6),int) for _ in range(4)];names=['无','找回目标','新增漏检','排除误圈','新增误圈']
 for v in r:
  y,x=int(v['自上而下行_从1计'])-1,int(v['自左而右列_从1计'])-1
  for k,s in enumerate(['人工参照','学生A','学生B']):arrs[k][y,x]=int(v[s])
  arrs[3][y,x]=names.index(v['变化'])
 f,axes=plt.subplots(1,4,figsize=(6.1,1.65));f.subplots_adjust(left=.02,right=.98,top=.82,bottom=.23,wspace=.12)
 for n,(ax,z,s) in enumerate(zip(axes,arrs,['人工参照','学生 A','学生 B','预测变化'])):
  for (i,j),v in np.ndenumerate(z):
   col=['#eff1f0','#9fbdcf','#e3be95','#b5cfbc','#c9b8cc'][v] if n==3 else '#5e6a70' if v else '#eff1f0'
   ax.add_patch(Rectangle((j,i),1,1,facecolor=col,edgecolor='white',lw=.8))
   if n==3 and v:ax.text(j+.5,i+.5,str(v),va='center',ha='center',fontsize=8.6,c=INK)
  ax.set(xlim=(0,6),ylim=(5,0),aspect='equal');ax.axis('off');ax.set_title(s,fontsize=8.5)
 f.text(.5,.095,'1 找回目标　　　2 新增漏检　　　3 排除误圈　　　4 新增误圈',ha='center',fontsize=8.1)
 save(f,'图B-1')
def heatmap():
 df=pd.DataFrame(records('c4_双参照60单元'));sp=list(dict.fromkeys(df.species));f,axes=plt.subplots(1,2,figsize=(6.10,3.6));f.subplots_adjust(left=.158,right=.991,top=.78,bottom=.07,wspace=.11)
 cm=LinearSegmentedColormap.from_list('signed',['#e1ba93','#fff','#a4c2d1'])
 for j,(ax,m) in enumerate(zip(axes,['UNet-R34','DeepLabV3-R50'])):
  z=np.array([[float(df[(df.model==m)&(df.species==s)&(df.K==str(k))].iloc[0]['delta_'+ref+'_ref_iou']) for k in (4,8,16) for ref in ('human','glf')] for s in sp])
  ax.imshow(z,cmap=cm,norm=TwoSlopeNorm(0,-20,20),aspect='auto',interpolation='nearest');ax.set_yticks(np.arange(len(sp)),sp if j==0 else ['']*len(sp));ax.set_xticks(range(6),['人工','算法']*3);ax.xaxis.tick_top();ax.tick_params(length=0,labelsize=8.1,pad=2)
  for (i,k),v in np.ndenumerate(z):ax.text(k,i,f'{v:+.2f}',ha='center',va='center',fontsize=7.4,c=INK)
  for x in [1.5,3.5]:ax.axvline(x,color='#7b8588',lw=.45)
  for x,k in zip([1/6,3/6,5/6],[4,8,16]):ax.text(x,1.09,'K = '+str(k),transform=ax.transAxes,ha='center',fontsize=8)
  ax.text(.5,1.19,'（'+('a','b')[j]+'）'+('U-Net R34','DeepLabV3 R50')[j],transform=ax.transAxes,ha='center',fontsize=8.6)
 save(f,'图B-2')
if __name__=='__main__':coverage();roles();budget();capture();pixels();heatmap()
