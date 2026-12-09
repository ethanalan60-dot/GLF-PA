import os
from pathlib import Path
import math,re,json,pandas as pd
import rasterio as rio
from rasterio.warp import transform as transform_xy
from shapely.geometry import Polygon
HOME=Path(__file__).resolve().parent
PROJECT=HOME.parents[1];m=HOME/'orthomosaic114';p=json.loads((m/'protocol.json').read_text('utf8'))
locations=pd.read_csv(os.path.join(os.environ['MORPHO_HISTORICAL_STUDY'], 'thesis/chapter02_revision/tables/data_44_species_sources.csv'),dtype={'source':str})
locations=locations[locations.species=='刺萼龙葵'].set_index('source')
with rio.open(PROJECT/'114.tif') as q:
 extent=Polygon([q.transform*item for item in [(0,0),(q.width,0),(q.width,q.height),(0,q.height)]])
 target=q.crs
rows=[]
for i in p['support']:
 source=i.split('_')[2]
 with rio.open(locations.loc[source].ortho_path) as f:
  y,x=map(int,re.search(r'_r(\d+)_c(\d+)',i).groups())
  points=[f.transform*pt for pt in [(x,y),(x+1024,y),(x+1024,y+1024),(x,y+1024)]]
  X,Y=transform_xy(f.crs,target,*zip(*points));polygon=Polygon(zip(X,Y))
  rows.append([i,source,polygon.intersection(extent).area,polygon.distance(extent),str(target)])
pd.DataFrame(rows,columns=['support_tile','support_source','intersection_with_mosaic_extent_m2','distance_to_mosaic_extent_m','comparison_crs']).to_csv(m/'support_footprints_check.csv',index=False)
print(len(rows),max(r[2] for r in rows),min(r[3] for r in rows))

