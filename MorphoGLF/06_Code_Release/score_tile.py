"""Export the study's review scores for eligible 256-pixel cores of one native tile."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from mapping import ROOT, TilePredictor
from region_descriptors import descriptors

sys.path.insert(0,str(ROOT/'src/Study/03_internal_experiments/occurrence'))
from proposals import isolated_proposal_scores

def region_table(probabilities,valid,tile_id,pixel_area,method='spatial_conditional'):
    if pixel_area<=0 or not np.isfinite(pixel_area):
        raise ValueError('Pixel area must be a positive number of square metres.')
    whole,fine=probabilities['whole'],probabilities['fine']
    probability=probabilities[method]
    mask=(probability>=.5)&valid
    records=descriptors(probability,np.abs(whole-fine),mask,valid,pixel_area,tile_id)
    scores=isolated_proposal_scores(whole,fine,mask,valid,[(r['y'],r['x']) for r in records])
    for row,score in zip(records,scores):
        row.update(readout=method,proposal=score)
    return pd.DataFrame(records,columns=['tile','x','y','valid','area','entropy','view_difference','signed','uncertainty','readout','proposal'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['image','valid','config','output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--tile',required=True)
    p.add_argument('--pixel-area',required=True,type=float)
    p.add_argument('--models-dir',type=Path)
    a=p.parse_args()
    with Image.open(a.image) as im:rgb=np.asarray(im.convert('RGB'))
    with Image.open(a.valid) as im:valid=np.asarray(im.convert('L'))>0
    if rgb.shape[:2]!=valid.shape:raise ValueError('RGB and valid mask must align on their native grid.')
    predictor=TilePredictor(a.config,a.models_dir)
    region_table(predictor.probabilities(rgb,valid),valid,a.tile,a.pixel_area).to_csv(a.output,index=False)
