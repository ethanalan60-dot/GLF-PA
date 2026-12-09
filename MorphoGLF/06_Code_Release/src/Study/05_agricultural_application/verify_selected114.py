"""Independently decode every pixel of the chosen and matched full-scene GeoTIFFs."""
import json
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.windows import Window
from contextlib import ExitStack
D=Path(__file__).resolve().parent/'orthomosaic114/unified14_shared'
src=D.parents[1].parents[1]/'114.tif'
def main():
 arms=['equal14','shared_combined'];grid=pd.read_csv(D/'grid256.csv.gz').set_index(['y','x']);whole=pd.read_csv(D/'whole_scene.csv').set_index('method')
 totals={m:[0,0] for m in arms};n=0;cells=set()
 with ExitStack() as st:
  original=st.enter_context(rio.open(src));ds={m:st.enter_context(rio.open(D/(m+'.tif'))) for m in arms}
  for dt in ds.values():assert (dt.shape,dt.crs,dt.transform,dt.nodata)==(original.shape,original.crs,original.transform,255)
  for y in range(0,original.height,256):
   for x in range(0,original.width,256):
    win=Window(x,y,min(256,original.width-x),min(256,original.height-y));v=original.read(4,window=win)>0;nv=int(v.sum())
    record=grid.loc[(y,x)] if nv else None
    if nv:assert int(record.valid)==nv;cells.add((y,x))
    for m,dt in ds.items():
     raster=dt.read(1,window=win);assert np.array_equal(v,raster!=255) and np.all(raster[v]<=1);ng=int(np.count_nonzero(raster==1))
     assert ng==(int(record[m]) if nv else 0)
     totals[m][0]+=nv;totals[m][1]+=ng
    n+=1
  assert len(cells)==len(grid)
  checked_shape=original.shape;checked_crs=original.crs.to_string()
 for m,(v,p) in totals.items():assert (v,p)==(int(whole.loc[m,'valid_pixels']),int(whole.loc[m,'target_pixels']))
 (D/'pixel_verification.json').write_text(json.dumps(dict(decoded_native_complete_rasters=arms,window_count=n,valid_cells=len(cells),whole_area_counts=totals,source_shape=checked_shape,crs=checked_crs),indent=2),'utf8')
if __name__=='__main__':main()
