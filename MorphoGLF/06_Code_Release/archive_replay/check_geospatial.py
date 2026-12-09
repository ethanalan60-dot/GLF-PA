from common import *
import rasterio, re
from rasterio.warp import transform
def verify():
 dest=BASE/'02_Figures/Geospatial';g=csvread(dest/'grid256.csv.gz').set_index(['y','x']);whole=csvread(dest/'whole_scene.csv').set_index('method')
 records=[];geom=js(dest/'reference_footprints.geojson')['features']
 for key in ['equal14','shared_combined']:
  source=dest/(key+'.tif');nv=npix=cells=0
  with rasterio.open(source) as d:
   aff=d.transform;area=abs(aff.a*aff.e-aff.b*aff.d)
   for _,w in d.block_windows(1):
    a=d.read(1,window=w);v=a!=d.nodata;n=int(v.sum())
    if not n:continue
    count=int(np.count_nonzero(a==1));assert np.all((a==0)|(a==1)|~v)
    row=g.loc[int(w.row_off),int(w.col_off)];assert (n,count)==(int(row.valid),int(row[key]))
    nv+=n;npix+=count;cells+=1
   errs=[]
   for ft in geom:
    gx,gy=np.asarray(ft['geometry']['coordinates'][0]).T
    xx,yy=transform('EPSG:4326',d.crs,gx,gy)
    row,col=map(int,re.search(r'_r(\d+)_c(\d+)_',ft['properties']['tile']).groups())
    exp=[aff*(col,row),aff*(col+1024,row),aff*(col+1024,row+1024),aff*(col,row+1024)]
    e=max(min(np.hypot(x-a,y-b) for a,b in exp) for x,y in zip(xx[:-1],yy[:-1]));assert e<.02;errs.append(e)
   r=whole.loc[key];assert (nv,npix)==(int(r.valid_pixels),int(r.target_pixels));records.append(dict(method=key,source=source.name,sha256=sha(source),crs=str(d.crs),valid_native_pixels=nv,predicted_native_pixels=npix,pixel_area_m2=area,valid_area_m2=nv*area,predicted_cover_m2=npix*area,nonempty_cells=cells,checked_reference_polygons=len(geom),max_corner_discrepancy_m=max(errs)))
 putcsv(pd.DataFrame(records),dest/'native_pixel_recount.csv');print(pd.DataFrame(records)[['method','valid_area_m2','predicted_cover_m2','max_corner_discrepancy_m']].to_string(index=False))
if __name__=='__main__':verify()
