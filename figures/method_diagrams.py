from pathlib import Path
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch
W=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'font.size':10})
fig,(a,b)=plt.subplots(1,2,figsize=(7.3,2.65),gridspec_kw={'width_ratios':[1,1.5]})
for i,(x,y) in enumerate([(0,0),(384,0),(0,384),(384,384)]):
 a.add_patch(Rectangle((x+i*2,y+i*2),640,640,fill=False,color=['#007672','#bd632b','#60824a','#554488'][i],lw=2))
a.axvspan(384,640,color='#558673',alpha=.15);a.set(xlim=(-20,1050),ylim=(1040,-20),aspect='equal',xticks=[0,384,640,1024],yticks=[0,384,640,1024],title='四个窗口在原图中的位置')
x=np.arange(640);f=np.maximum(np.hanning(640),.05)
b.plot(x,f,label='左窗口',color='#007672');b.plot(x+384,f,label='右窗口',color='#bd632b');b.axvspan(384,640,color='#558673',alpha=.15);b.set(xlim=(0,1024),ylim=(0,1.08),xlabel='原图列坐标（像素）',ylabel='一维窗权',title='重叠256像素，边缘窗权下限0.05');b.legend(frameon=False)
fig.tight_layout();fig.savefig(W/'Hann.png',dpi=240);plt.close(fig)
fig,a=plt.subplots(figsize=(7.2,1.65));a.axis('off');cols=['影像与坐标','GLF-PA预标注','区域审核','同坐标导出'];details=['切片／有效区','加载物种预测头','列表定位与编辑','掩膜／面积统计']
for j,(title,detail) in enumerate(zip(cols,details)):
 x=.008+j*.255;a.add_patch(FancyBboxPatch((x,.23),.213,.57,boxstyle='round,pad=.006',fc='#f1f6f4',ec='#43675b',transform=a.transAxes));a.text(x+.106,.62,title,ha='center',va='center',weight='bold',transform=a.transAxes);a.text(x+.106,.39,detail,ha='center',va='center',fontsize=9,transform=a.transAxes)
 if j<3:a.annotate('',xy=(x+.25,.51),xytext=(x+.219,.51),arrowprops={'arrowstyle':'->'},xycoords='axes fraction')
fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98);fig.savefig(W/'软件模块.png',dpi=230);plt.close(fig)
