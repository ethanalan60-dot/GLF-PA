"""重绘第四章图4-2至4-6。输入和输出均相对于本脚本；不读取任何训练权重。"""
from pathlib import Path
import json
import hashlib
import platform

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

base=Path(__file__).resolve().parent
data=base/'数据'
out=base/'图件'
assets=out/'真实素材'
font_file=Path('C:/Windows/Fonts/msyh.ttc')
font=FontProperties(fname=str(font_file)).get_name() if font_file.exists() else 'Noto Sans CJK SC'
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':9.5,'axes.labelsize':9.5,'axes.titlesize':10.5,'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.4,'savefig.facecolor':'white','figure.facecolor':'white'})
width=6.35
col_ink='#172b37'
col_teal='#006c66'
col_orange='#a65a1e'
species=['互花米草','凤眼莲','狐尾藻','薇甘菊','飞机草','刺萼龙葵','反枝苋','长刺蒺藜草','加拿大一枝黄花','田菁']
pilot=['狐尾藻','飞机草','刺萼龙葵','加拿大一枝黄花']
files=[]
def table(pattern):
    return pd.read_csv(next(data.glob(pattern)),encoding='utf-8-sig')
def finish(fig,n):
    for ext in ['svg','pdf','png']:
        fn=out/f'fig4_{n}.{ext}'
        fig.savefig(fn,dpi=400,bbox_inches=None,pad_inches=0)
        files.append({'文件':fn.name,'SHA256':hashlib.sha256(fn.read_bytes()).hexdigest(),'画布英寸':[float(v) for v in fig.get_size_inches()],'输出栅格DPI':400})
    plt.close(fig)
def pic(path,mode):
    with Image.open(path) as f: return np.asarray(f.convert(mode))
def add_im(ax,arr,gray=False):
    ax.imshow(arr,cmap='gray' if gray else None,vmin=0 if gray else None,vmax=1 if gray else None,interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])
    for sp in ax.spines.values():sp.set_visible(False)
def f2():
    rows=table('六十个物种单元.csv')
    fig,axes=plt.subplots(1,2,figsize=(width,3.8))
    fig.subplots_adjust(left=.157,right=.992,top=.795,bottom=.06,wspace=.105)
    c=LinearSegmentedColormap.from_list('signed',['#b56335','#f3dec8','#ffffff','#cfe7e1','#4c9a8c'])
    for n,(ax,model,title) in enumerate(zip(axes,['UNet-R34','DeepLabV3-R50'],['a  U-Net R34','b  DeepLabV3 R50'])):
        vals=np.array([[rows[(rows.model==model)&(rows.species==sp)&(rows.K==k)]['delta_'+ref+'_ref_iou'].iloc[0] for k in [4,8,16] for ref in ['human','glf']] for sp in species])
        ax.imshow(vals,cmap=c,norm=Normalize(-20,20),interpolation='nearest',aspect='auto')
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v=vals[i,j]
                ax.text(j,i,f'{v:+.2f}'.replace('-','−'),ha='center',va='center',color='#13232b',fontsize=6.5)
        for j in [1.5,3.5]:
            ax.axvline(j,c='#65797e',linewidth=.55)
        for i in np.arange(.5,9.6,1.0):
            ax.axhline(i,c='#d6dfdd',lw=.45)
        ax.set_yticks(range(10));ax.set_yticklabels(species if n==0 else ['']*10)
        ax.set_xticks(range(6));ax.set_xticklabels(['人','师']*3)
        ax.xaxis.tick_top();ax.tick_params(axis='x',length=0,labelsize=8,pad=2)
        ax.tick_params(axis='y',length=0,labelsize=8,pad=3)
        for sp in ax.spines.values():sp.set_visible(False)
        for mid,k in [(1/6,4),(.5,8),(5/6,16)]:
            ax.text(mid,1.11,'K'+str(k),transform=ax.transAxes,ha='center',va='center',fontsize=9)
        ax.text(.5,1.22,title,transform=ax.transAxes,ha='center',va='center',fontsize=10.5,fontweight='bold',color=col_ink)
    finish(fig,2)
def f3():
    cases=table('c4_图4-3*.csv')
    fig,axes=plt.subplots(2,5,figsize=(width,2.98))
    fig.subplots_adjust(left=.105,right=.994,bottom=.08,top=.875,wspace=.045,hspace=.22)
    for n,r in cases.iterrows():
        root=assets/'图4-3两组同坐标原始数组'
        def case(key,mode):
            return pic(root/Path(r[key+'_路径']).name,mode)
        rgb=case('原图','RGB')
        masks=[case(k,'L')>0 for k in ['审核','教师','学生A','学生B']]
        valid=case('有效区','L')>0
        assert all(m.shape==rgb.shape[:2] for m in masks+[valid])
        for j,arr in enumerate([rgb]+[m&valid for m in masks]):
            ax=axes[n,j];add_im(ax,arr,gray=j>0)
            for side in ax.spines.values():
                side.set_visible(True);side.set_edgecolor('#728681');side.set_linewidth(.45)
            if n==0:ax.set_title(['航拍原图','人工审核','教师预标注','人工标签训练','算法标签训练'][j],fontsize=8.2,pad=3)
            if j==0:ax.set_ylabel(r['物种']+'\n'+(['117-006','024-015'][n]),rotation=0,ha='right',va='center',labelpad=3.2,fontsize=7.7)
            if j>2:ax.set_xlabel(f"IoU {r['人工训练IoU' if j==3 else '算法训练IoU']:.2f}%",fontsize=8.0,labelpad=2)
    finish(fig,3)
def f4():
    crop=table('c4_图4-4*.csv')
    fig,axes=plt.subplots(2,5,figsize=(width,2.93))
    fig.subplots_adjust(left=.08,right=.994,top=.88,bottom=.10,wspace=.055,hspace=.10)
    for i,r in crop.iterrows():
        sp=r['物种']
        rgb=pic(assets/f'图4-4_{sp}_RGB.png','RGB')
        native=[];scaled=[]
        for arm in 'HT':
            with np.load(assets/f'图4-4_{sp}_{arm}.npz') as a:
                m=a['masked_native']
                y=a['after_area']
                assert np.array_equal(y,a['loss_target_even'][0]) or np.array_equal(y,a['loss_target_odd'][0])
                native.append(m[r.y0:r.y1,r.x0:r.x1]);scaled.append(y[r['损失格y0']:r['损失格y1'],r['损失格x0']:r['损失格x1']])
        for j,arr in enumerate([rgb]+native+scaled):
            ax=axes[i,j];add_im(ax,arr,j!=0)
            if i==0:ax.set_title(['原图与窗口','人工原标签','教师原标签','人工监督格','教师监督格'][j],fontsize=8.5,pad=3)
            if j==0:
                ax.set_ylabel(sp,ha='right',va='center',rotation=0,fontsize=8,labelpad=3)
                for lw,ec in [(2.8,'#171717'),(1.45,'#ffdf00')]:
                    ax.add_patch(Rectangle((r.x0-.5,r.y0-.5),r.x1-r.x0,r.y1-r.y0,lw=lw,ec=ec,fc='none'))
            else:
                for side in ax.spines.values():
                    side.set_visible(True);side.set_edgecolor('#78908f');side.set_linewidth(.4)
    fig.text(.50,.045,'黑 = 背景（0）　　 灰 = 部分覆盖　　 白 = 前景（1）',ha='center',fontsize=8)
    finish(fig,4)
def f5():
    capture=table('c4_完整预算捕获.csv')
    rois=table('c4_图4-5*.csv')
    fig=plt.figure(figsize=(width,4.72))
    gs=fig.add_gridspec(2,3,left=.095,right=.99,top=.925,bottom=.415,wspace=.24,hspace=.45,width_ratios=[1,1,1.05])
    chart_axes=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]
    methods=[('risk_diverse','风险优先',col_teal,'o','-'),('entropy_diverse','概率熵',col_orange,'s','--'),('gl_disagreement_diverse','视图分歧','#476f9d','^','-.'),('uniform_random','随机','#575861','x',':')]
    handles=[]
    for n,(sp,ax) in enumerate(zip(pilot,chart_axes)):
        for method,label,color,marker,ls in methods:
            v=capture[(capture.species==sp)&(capture.method==method)].sort_values('budget')
            line,=ax.plot(v.budget*100,v.error_capture*100,marker=marker,color=color,ms=3,ls=ls,lw=1.1)
            if n==0:handles.append(line)
        ax.set_title(sp,fontsize=8.8,pad=2)
        ax.set_xlim(-1,21);ax.set_ylim(-3,82);ax.set_xticks([0,5,10,20]);ax.set_yticks([0,40,80])
        ax.tick_params(labelsize=8,pad=1,length=2)
        ax.grid(axis='y',color='#dce2e4',lw=.5);ax.set_axisbelow(True)
        if n%2==0:ax.set_ylabel('捕获率（%）',fontsize=7.8,labelpad=1)
        if n//2==1:ax.set_xlabel('核心预算（%）',fontsize=7.8,labelpad=1)
    real=fig.add_subplot(gs[:,2])
    rgb=pic(assets/'图4-5_RGB.png','RGB');h,t,v=[pic(assets/f'图4-5_{arm}.png','L')>0 for arm in 'HTV']
    add_im(real,rgb);real.set_title('狐尾藻 117-022',fontsize=8.7,pad=3)
    def boxes(ax):
        for _,r in rois.iterrows():
            for lw,c in [(1.9,'black'),(.9,'white')]:
                ax.add_patch(Rectangle((r.x-.5,r.y-.5),r.width,r.height,edgecolor=c,facecolor='none',linewidth=lw))
    boxes(real);real.set_xlabel('实际选中核心',fontsize=8.5)
    fig.legend(handles,[m[1] for m in methods],ncol=4,loc='center',bbox_to_anchor=(.52,.297),frameon=False,fontsize=8,handlelength=1.6,columnspacing=1.3)
    bottom=fig.add_gridspec(1,2,left=.18,right=.82,top=.247,bottom=.027,wspace=.25)
    for n,(label,m) in enumerate([('审核前景中的漏检',h&~t&v),('审核背景中的误圈',~h&t&v)]):
        ax=fig.add_subplot(bottom[0,n]);add_im(ax,m,True);boxes(ax)
        ax.set_title(label,fontsize=8.5,pad=2)
    finish(fig,5)
def f6():
    detail=table('c4_图4-6*.csv');all_rows=table('c4_joint_student_pairs.csv')
    pairs=all_rows[(all_rows.baseline=='B')&(all_rows.condition=='C')]
    assert len(pairs)==12
    fig=plt.figure(figsize=(width,3.1))
    grid=fig.add_gridspec(1,5,left=.01,right=.99,top=.87,bottom=.55,wspace=.045)
    rgb=pic(assets/'图4-6_RGB.png','RGB')
    with np.load(assets/'图4-6_H.npz') as obj:h=obj['after_area']
    panels=[('刺萼龙葵原图',rgb,False)]
    for arm,title in [('B','分散'),('C','成片')]:
        arr=np.load(assets/f'图4-6_{arm}.npy')
        fn=arr<h-1e-6;fp=arr>h+1e-6
        row=detail[detail['控制臂']==arm].iloc[0]
        assert fn.sum()==row['漏检监督格'] and fp.sum()==row['误圈监督格']
        panels.extend([(title+' · 漏检',fn,True),(title+' · 误圈',fp,True)])
    for j,(label,arr,gray) in enumerate(panels):
        ax=fig.add_subplot(grid[0,j]);add_im(ax,arr,gray);ax.set_title(label,fontsize=8.1,pad=3)
    ax=fig.add_axes([.19,.17,.755,.245]);ax.axvline(0,c=col_ink,lw=.8)
    symbols=[(731,'o',col_teal),(17,'^',col_orange),(42,'s','#476f9d')]
    for i,sp in enumerate(pilot):
        sub=pairs[pairs.species==sp]
        ax.hlines(i,sub.delta_pp.min(),sub.delta_pp.max(),color='#9ba8ab',lw=1.15)
        for seed,marker,color in symbols:
            row=sub[sub.seed==seed].iloc[0]
            ax.plot(row.delta_pp,i,marker=marker,mfc='white' if seed==17 else color,mec=color,ms=4.4,ls='none')
    ax.set_ylim(3.6,-.6);ax.set_xlim(-32,7)
    ax.set_yticks(range(4));ax.set_yticklabels(pilot);ax.set_xticks([-30,-20,-10,0,5])
    ax.set_xlabel('成片错误减分散错误的学生 IoU 差（百分点）',fontsize=8.7,labelpad=1)
    ax.tick_params(labelsize=8,pad=1,length=2)
    hds=[Line2D([],[],marker=m,markevery=[1],lw=0,mfc='white' if sd==17 else c,mec=c,ms=4.5) for sd,m,c in symbols]
    fig.legend(hds,[f'种子 {sd}' for sd,_,_ in symbols],loc='center',bbox_to_anchor=(.57,.48),frameon=False,ncol=3,fontsize=8,columnspacing=1.1,handlelength=1)
    finish(fig,6)

if __name__=='__main__':
    for draw in [f2,f3,f4,f5,f6]:draw()
    (data/'绘图导出清单.json').write_text(json.dumps({'程序':'重绘实证图.py','Python':platform.python_version(),'matplotlib':mpl.__version__,'图件':files},ensure_ascii=False,indent=2),encoding='utf8')


