"""仅从随包原图与掩膜重绘图3-2/3-4。--check只在内存中绘制。"""
from pathlib import Path
import argparse,hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,patheffects
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from PIL import Image
import pandas as pd
import numpy as np
import cv2

SOURCE=Path(__file__).resolve().parent/"第三章案例原始配对"
def read(r,mode):
    p=SOURCE/r.bundle_file
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r.sha256
    return np.asarray(Image.open(p).convert(mode))
def paint(ax,rgb,r,mark=False):
    x,y,x1,y1=[int(r[k]) for k in ["left","top","right_exclusive","bottom_exclusive"]]
    ax.imshow(rgb[y:y1,x:x1],extent=(x,x1,y1,y),interpolation="antialiased")
    if mark:
        a=read(r,"L")>0
        assert a.shape==rgb.shape[:2]
        cc,_=cv2.findContours(a.astype("uint8"),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        paths=[np.vstack((t[:,0,:],t[:1,0,:]))+.5 for t in cc if len(t)>1]
        lc=LineCollection(paths,colors="#57ffdd",linewidths=.62,capstyle="round")
        lc.set_path_effects([patheffects.Stroke(linewidth=1.05,foreground="#12433e"),patheffects.Normal()])
        ax.add_collection(lc)
    ax.set(xlim=(x,x1),ylim=(y1,y),aspect="equal");ax.axis("off")
def make(rows,figure):
    t=rows[rows.figure==figure]
    items=t[["species","review_id"]].drop_duplicates().itertuples(index=False,name=None)
    titles={"3-2":["完整切片","局部原图","全图预测","回拼预测","融合预测"],
            "3-4":["局部原图","人工审核","DINOv3 对照","GLF-PA"]}[figure]
    panels={"3-2":["完整图","局部原图","全图预测","回拼预测","融合预测"],
            "3-4":["局部原图","人工审核","DINOv3","GLF-PA"]}[figure]
    n=t.species.nunique(); f,axes=plt.subplots(n,len(titles),figsize=(6.5,3.18 if figure=="3-2" else 6.15))
    f.subplots_adjust(left=.125,right=.992,bottom=.045,top=.92,wspace=.07,hspace=.29)
    for ax,title in zip(axes[0],titles):ax.set_title(title,fontsize=9,pad=3)
    for i,(species,sid) in enumerate(items):
        sub=t[(t.species==species)&(t.review_id==sid)].set_index("panel")
        rgb=read(sub.loc["局部原图"],"RGB")
        for j,panel in enumerate(panels):
            r=sub.loc[panel]; ax=axes[i,j]
            paint(ax,rgb,r,r.field!="image")
            if panel=="完整图":
                rect=sub.loc["局部原图"]
                x,y,x1,y1=[int(rect[k]) for k in ["left","top","right_exclusive","bottom_exclusive"]]
                ax.add_patch(Rectangle((x,y),x1-x,y1-y,fill=False,edgecolor="#ffdb45",lw=1.05))
            if pd.notna(r.native_iou):
                ax.text(.5,-.045,f"整图 {float(r.native_iou)*100:.1f}%",transform=ax.transAxes,
                        fontsize=8.2,ha="center",va="top")
            if j==0:
                ax.text(-.05,.5,species+"\n"+sid,transform=ax.transAxes,fontsize=8.2,ha="right",va="center")
    return f
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"重绘案例输出")
    args=parser.parse_args()
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none","axes.unicode_minus":False})
    rows=pd.read_csv(SOURCE/"图3-2与图3-4面板清单.csv",dtype={"figure":str,"review_id":str})
    for number in ("3-2","3-4"):
        fig=make(rows,number)
        fig.canvas.draw()
        if not args.check:
            args.out.mkdir(exist_ok=True,parents=True)
            for ext in ("svg","png","pdf"):
                fig.savefig(args.out/("fig"+number.replace("-","_")+"."+ext),dpi=420,facecolor="white")
        plt.close(fig)

