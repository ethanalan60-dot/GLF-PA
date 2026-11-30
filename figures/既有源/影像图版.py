"""按图框与原生像素比例排列真实影像。局部坐标、比例尺和掩膜均取自随包索引。"""
from 方法与评价图 import *
from PIL import ImageDraw
import pandas as pd
from matplotlib import patheffects
from matplotlib.collections import LineCollection
import importlib.util
def records(k):return list(csv.DictReader((DATA/'底表'/(k+'.csv')).open(encoding='utf-8-sig')))
def read(p,mode):
 with Image.open(p) as im:return np.asarray(im.convert(mode))
def outlines(a,array,x,y,w,h,color='#fcf4db',lw=.46,back='#30302b'):
 hh,ww=array.shape[:2];s=min(w/ww,h/hh);x+=(w-s*ww)/2;y+=(h-s*hh)/2
 cc,_=cv2.findContours(array.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
 paths=[np.vstack([c[:,0,:],c[0,0,:]]) for c in cc if len(c)>1]
 if paths:
  paths=[(z+.5)*s+[x,y] for z in paths];cs=LineCollection(paths,linewidths=lw,colors=color,zorder=4)
  cs.set_path_effects([patheffects.Stroke(linewidth=lw+.6,foreground=back),patheffects.Normal()]);a.add_collection(cs)
def scale(a,x,y,length):
 rule(a,x,y,x+length,y,'#171717','-',2.6);rule(a,x,y,x+length,y,'white','-',1.28)
def ten():
 rr=records('c2_图2-1照片与图框');assert len(rr)==10
 for g,sub in enumerate([rr[:5],rr[5:]]):
  f,a=canvas(88);size=25.7
  for j,r in enumerate(sub):
   c=DATA/'十种植物图版';sp=r['species'];ident=r['review_id']
   rgb=read(next(c.glob('*_'+sp+'_'+ident+'_RGB.png')),'RGB');mask=read(next(c.glob('*_'+sp+'_'+ident+'_人工审核.png')),'L')
   assert rgb.shape[:2]==mask.shape
   x=15+j*27.8;txt(a,x+size/2,2.6,sp,8.6)
   for i,im in enumerate([rgb,mask,rgb]):
    y=5.5+i*27;px,py,W,H=pic(a,x,y,size,size,im,i==1,0 if i==1 else None,255 if i==1 else None,interp='nearest' if i==1 else 'antialiased')
    if i==0:scale(a,px+1.25,py+H-1.75,.5*W/rgb.shape[1]/float(r['gsd_x_m_px']))
    if i==2:outlines(a,mask>0,x,y,size,size)
  for i,t in enumerate(['原图','人工\n掩膜','轮廓\n叠加']):txt(a,7.0,18.35+27*i,t,8.3)
  save(f,'图2-1'+('a' if g==0 else 'b'))
def geographic():
 f=plt.figure(figsize=(5.65,4.55));a=f.add_axes([.14,.12,.78,.855]);a.set_facecolor('#f1f5f7')
 for obj in json.loads((DATA/'底表/data_natural_earth_land.geojson').read_text('utf8'))['features']:
  geom=obj['geometry'];pp=geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']] if geom['type']=='Polygon' else []
  for part in pp:
   for j,ring in enumerate(part):
    xy=np.array(ring);a.fill(xy[:,0],xy[:,1],fc='#f8f7f2' if j==0 else '#f1f5f7',ec='#bbc2c3',lw=.45,zorder=.1)
 df=pd.DataFrame(records('data_44_species_sources'));df[['lat','lon','formal_n']]=df[['lat','lon','formal_n']].astype(float)
 for kept,marker,fc,ec,label in [(False,'o','white',GOLD,'仅在来源池'),(True,'s',BLUE,'white','正式样本底图')]:
  sub=df[(df.formal_n>0)==kept];a.scatter(sub.lon,sub.lat,marker=marker,s=29,facecolors=fc,edgecolors=ec,lw=.9,zorder=4,label=label)
 labels=[('099','张掖',(-8,9)),('100','呼和浩特',(-40,8)),('050','赤峰',(7,7)),('107','阳高',(8,-9)),('065','杭州',(-25,-11)),('125','青浦',(7,8)),('011','昆明',(-26,-9)),('117','重庆',(7,7)),('013','安顺',(-26,4)),('077','北海',(-31,0)),('001','陆丰',(8,7)),('121','深圳',(12,-10)),('017','中山',(-21,9)),('006','临高、海口',(-47,1)),('024','三亚',(6,-7))]
 for ident,lab,off in labels:
  z=df[df.source==ident]
  if len(z):
   row=z.iloc[0];a.annotate(lab,(row.lon,row.lat),xytext=off,textcoords='offset points',fontsize=8.5,zorder=5,arrowprops={'arrowstyle':'-','lw':.42,'color':'.35'},bbox={'facecolor':'white','alpha':.78,'linewidth':0,'pad':.35})
 a.set(xlim=(97,125),ylim=(16,46),xlabel='东经（°）',ylabel='北纬（°）');a.set_aspect(1.15);a.grid(lw=.35,c='#d5d8d9');a.legend(loc='upper left',frameon=False,fontsize=8.4)
 save(f,'图2-2')
def annotation():
 di=DATA/'采集实例';d=json.loads((di/'定位.json').read_text('utf8'));photo=read(di/'航片.png','RGB');dom=read(di/'正射缩览.png','RGB');rgb=read(di/'image.png','RGB');valid=read(di/'valid.png','L')>0
 def drawmask(name):
  j=json.loads((di/(name+'.json')).read_text('utf-8-sig'));im=Image.new('L',(j['imageWidth'],j['imageHeight']));draw=ImageDraw.Draw(im)
  for obj in j['shapes']:
   if len(obj['points'])>=3:draw.polygon([tuple(x) for x in obj['points']],fill=1)
  return (np.asarray(im)>0)&valid
 candidate=drawmask('candidate_json');h=drawmask('reviewed_json');assert np.array_equal(h,(read(di/'binary.png','L')>0)&valid)
 row=records('data_annotation_example')[0];assert (candidate^h).sum()==int(row['changed_pixels'])
 f,a=canvas(83);labels=['原始航片','正射影像与切片位置','原生切片','算法候选轮廓','人工审核后轮廓','审核掩膜']
 for i,(title,im) in enumerate(zip(labels,[photo,dom,rgb,rgb,rgb,h])):
  x=1+i%3*51.5;y=5.8+i//3*40.6;txt(a,x+25,y-3.2,'（'+chr(97+i)+'）'+title,8.3)
  px,py,W,H=pic(a,x,y,50,34.8,im,i==5,0 if i==5 else None,1 if i==5 else None,interp='nearest' if i==5 else 'antialiased')
  if i in (3,4):outlines(a,candidate if i==3 else h,x,y,50,34.8)
  if i==1:
   ow,oh=d['source_dom_size'];rect(a,px+W*d['x0']/ow,py+H*d['y0']/oh,W*1024/ow,H*1024/oh,'none','#3d3026',1.8,zorder=4);rect(a,px+W*d['x0']/ow,py+H*d['y0']/oh,W*1024/ow,H*1024/oh,'none','#f5ce83',1,zorder=4.5)
 save(f,'图2-3')
def details():
 rr=[r for r in records('plant_figure_sources') if r['figure']=='2-4'];f,a=canvas(99)
 for i,r in enumerate(rr):
  x=1+(i%2)*77.4;y=6+(i//2)*32.3;rgb=read(DATA/'局部判读'/(r['species']+'_'+r['review_id']+'_影像.png'),'RGB');mask=read(DATA/'局部判读'/(r['species']+'_'+r['review_id']+'_掩膜.png'),'L')>0
  l,t,rright,b=json.loads(r['crop_xyxy_exclusive']);txt(a,x+37.2,y-3,'（'+chr(97+i)+'）'+r['species']+' · '+r['note'],8.2)
  px,py,W,H=pic(a,x,y,36.3,25.5,rgb,interp='antialiased');hh,ww=mask.shape
  rect(a,px+l*W/ww,py+t*H/hh,(rright-l)*W/ww,(b-t)*H/hh,'none','#fff4b9',.9,zorder=4)
  crop=rgb[t:b,l:rright];xx,yy,ww,hh=pic(a,x+37.3,y,37.2,25.5,crop,interp='antialiased');outlines(a,mask[t:b,l:rright],x+37.3,y,37.2,25.5);scale(a,xx+1,yy+hh-1.2,.25*ww/(rright-l)/float(r['gsd_x_m_px']))
 save(f,'图2-4')
def legacy(name):
 p=ROOT/'原绘图代码'/name;spec=importlib.util.spec_from_file_location('local_plot_'+str(len(name)),p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def standard():
 # Other figures already specify pixel-coordinate crops. Retain their geometry and change the shared typography.
 m=legacy('重绘第三章同坐标案例.py');m.SOURCE=DATA/'第三章案例原始配对';rows=pd.read_csv(m.SOURCE/'图3-2与图3-4面板清单.csv',dtype={'figure':str,'review_id':str})
 for k in ('3-2','3-4'):
  f=m.make(rows,k);save(f,'图'+k)
 m=legacy('重绘实证图.py');m.assets=DATA/'第四章影像';m.table=lambda p:pd.read_csv(next((DATA/'底表').glob({'六十个物种单元.csv':'c4_双参照60单元.csv'}.get(p,p))),encoding='utf-8-sig')
 m.width=6.102;m.col_ink=INK;m.col_teal=BLUE;m.col_orange=GOLD
 plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':8.6,'axes.labelsize':8.6,'axes.titlesize':8.8,'text.color':INK})
 def emit(f,n):
  for ax in f.axes:
   for t in ax.texts:
    t.set_weight('normal');t.set_color(INK)
   ax.title.set_color(INK);ax.title.set_weight('normal')
  save(f,{2:'图B-2',3:'图4-2',4:'图4-3',6:'图B-3'}[n])
 m.finish=emit
 for fun in (m.f3,m.f4,m.f6):fun()
def location():
 import matplotlib.patheffects as pe
 di=DATA/'面积实例';meta=json.loads((di/'底图窗口.json').read_text('utf8'));r=records('c5_case_areas');f=plt.figure(figsize=(6.10,3.15));a=f.add_axes([.025,.08,.235,.81]);l,b,R,t=meta['bbox'];a.imshow(read(di/'正射缩览.png','RGB'),extent=(l,R,b,t),aspect='equal');a.set_title('（a）正射影像',fontsize=8.7)
 def label(ax,x,y,text):ax.text(x,y,text,ha='center',va='center',fontsize=7.6,color=INK,bbox=dict(fc='white',ec='none',alpha=.85,pad=.45))
 def geographic_bar(ax,x,y,length,caption,dy):
  ax.plot([x,x+length],[y,y],c='white',lw=1.5,path_effects=[pe.Stroke(linewidth=2.7,foreground='#222'),pe.Normal()]);label(ax,x+length/2,y+dy,caption)
 for i,v in enumerate(r):
  x,y=float(v['left_m']),float(v['bottom_m']);w=float(v['right_m'])-x;h=float(v['top_m'])-y
  a.add_patch(Rectangle((x,y),w,h,fill=False,ec='#222',lw=.8,path_effects=[pe.Stroke(linewidth=2.3,foreground='white'),pe.Normal()]))
  a.annotate(v['review'],(x,y+h),(x-5,y+9),ha='right',fontsize=7.5,arrowprops=dict(arrowstyle='-',lw=.6),bbox=dict(fc='white',ec='none',alpha=.86,pad=.4))
  ax=f.add_axes([.285+.355*i,.195,.33,.63]);rgb=read(di/(v['review']+'_原图.png'),'RGB');mask=read(di/(v['review']+'_审核.png'),'L')>0;ax.imshow(overlay(rgb,mask));ax.set_title('（'+('b','c')[i]+'）'+v['review']+'号切片',fontsize=8.6);geographic_bar(ax,50,915,1/float(v['gsd_x']),'1 m',-73);ax.set_xticks([]);ax.set_yticks([]);ax.set_xlabel('审核前景 '+f"{float(v['label_m2']):.3f} m²",fontsize=8.3)
 geographic_bar(a,l+3,b+5,20,'20 m',5);a.set_xticks([]);a.set_yticks([]);a.annotate('N',xy=(.85,.96),xytext=(.85,.80),xycoords='axes fraction',ha='center',fontsize=7.5,arrowprops=dict(arrowstyle='-|>',color=INK,lw=.6))
 save(f,'图4-7')
if __name__=='__main__':ten();geographic();annotation();details();standard();location()
