"""Map a projected RGB(A) orthomosaic with the frozen fourteen-view study implementation."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import cv2
import numpy as np
import rasterio
from rasterio.windows import Window
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src/Enhanced'))
import inference

class TilePredictor:
    """Keep the original encoder, upsampler and fitted head in memory across windows."""
    def __init__(self,configuration,models_dir=None):
        sys.path.insert(0,str(models_dir or ROOT/'src/GLF-PA_v1.0.1/models'))
        import decoder_engine
        import dinov3_encoder
        from boundary_transfer import load_upsampler
        cfg=inference.read(configuration);base=Path(configuration).resolve().parent
        torch.set_num_threads(2);cv2.setNumThreads(1)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.benchmark=True
        ck=base/cfg['checkpoint']
        if inference.digest(ck)!=cfg['head_sha256']:raise ValueError('Head digest differs from its fitted configuration.')
        model=decoder_engine.load_checkpoint(ck)
        if len(model[-1]['training_ids'])!=cfg['K'] or set(model[-1]['training_ids'])!=set(cfg['support_ids']):
            raise ValueError('Support roster mismatch.')
        self.encoder=dinov3_encoder
        self.backbone=self.encoder.encoder('cuda')
        self.head=model[:4];self.cfg=cfg
        self.reader=SimpleNamespace(engine=decoder_engine,logits=inference.logits)
        self.upsampler=load_upsampler()
        self.ridge=None
        if self.head[3]['architecture']=='linear':
            ck=base/cfg['ridge_checkpoint']
            if inference.digest(ck)!=cfg['ridge_sha256']:raise ValueError('Ridge digest mismatch.')
            self.ridge=torch.load(ck,map_location='cpu',weights_only=True)

    @torch.inference_mode()
    def probabilities(self,rgb,valid):
        from unified_fine import features_for_heads,scores,prepare_fine_bundle
        from shared_readout import shared_scores
        from linear_consensus import scores as conditional
        from ridge_fusion import ridge_probability
        rgb=np.ascontiguousarray(rgb,dtype=np.uint8)
        coarse,fine=inference.windows(*valid.shape)
        def encode(windows):
            return torch.stack([self.encoder.features(self.backbone,rgb[y:Y,x:X]).cpu().half() for y,Y,x,X in windows])
        image_id=hashlib.sha256(rgb.tobytes()).hexdigest()
        weights=self.backbone._iaps_encoder_metadata['weights_sha256']
        c=dict(features=encode(coarse),windows=coarse,size=list(valid.shape),image_sha256=image_id,weights_sha256=weights)
        fe=prepare_fine_bundle(c,dict(features=encode(fine),windows=fine,image_sha=image_id,weights=weights))
        hi=features_for_heads(self.upsampler,rgb,fe,{'head':self.head})['head']
        f=self.cfg['support_edge_fraction']
        p=scores(self.reader,c,fe,self.head,hi,valid,f)
        p.update(shared_scores(c,fe,inference.logits(c,self.head),inference.logits(fe,self.head),
                               rgb,valid,self.cfg['K'],f,p['fine'],p['fine_boundary']))
        ridge=np.zeros_like(p['fine'])
        if self.ridge is not None:
            old=torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32=False
                ridge=ridge_probability(self.ridge,c)
            finally:torch.backends.cuda.matmul.allow_tf32=old
        p.update(conditional(p['equal14'],p['shared_combined'],ridge,self.head[3]['architecture']))
        return p

def input_window(src,y,x):
    """Use the original 128-pixel halo and exactly one owner for each 768-pixel core."""
    h,w=min(768,src.height-y),min(768,src.width-x)
    top,left=max(0,y-128),max(0,x-128)
    bottom,right=min(src.height,y+896),min(src.width,x+896)
    read_window=Window(left,top,right-left,bottom-top)
    y0,x0=top-y+128,left-x+128
    valid=np.zeros((1024,1024),bool);rgb=np.zeros((1024,1024,3),np.uint8)
    region=np.s_[y0:y0+bottom-top,x0:x0+right-left]
    rgb[region]=np.moveaxis(src.read([1,2,3],window=read_window),0,2)
    valid[region]=src.dataset_mask(window=read_window)>0
    rgb[~valid]=0
    return Window(x,y,w,h),np.s_[128:128+h,128:128+w],rgb,valid

def map_scene(configuration,source,output,method,models_dir):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    with rasterio.open(source) as src:
        if not src.crs or not src.crs.is_projected or src.crs.linear_units_factor[1]!=1:
            raise ValueError('A projected metre-based CRS is required for square metres.')
        if src.count<3 or any(t!='uint8' for t in src.dtypes[:3]):raise ValueError('Expected uint8 RGB bands.')
        pixel_area=abs(src.transform.a*src.transform.e-src.transform.b*src.transform.d)
        model=TilePredictor(configuration,models_dir)
        threshold=float(model.cfg.get('operating_threshold',.5));total=positive=0
        profile=dict(driver='GTiff',width=src.width,height=src.height,count=1,dtype='uint8',crs=src.crs,
                     transform=src.transform,nodata=255,compress='deflate',tiled=True,blockxsize=256,blockysize=256)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            temp=Path(temp)
            with rasterio.open(temp/'prediction.tif','w',**profile) as pred,(temp/'grid256.csv').open('w',newline='') as h:
                grid=csv.writer(h);grid.writerow(['y','x','valid_pixels','target_pixels','cover_pct'])
                for y in range(0,src.height,768):
                    for x in range(0,src.width,768):
                        win,core,rgb,v=input_window(src,y,x);vcore=v[core]
                        result=np.full(vcore.shape,255,dtype=np.uint8)
                        if vcore.any():
                            scores=model.probabilities(rgb,v)[method][core]
                            result[vcore]=scores[vcore]>=threshold
                        pred.write(result,1,window=win)
                        total+=int(vcore.sum());positive+=int((result==1).sum())
                        for dy in range(0,vcore.shape[0],256):
                            for dx in range(0,vcore.shape[1],256):
                                tile=result[dy:dy+256,dx:dx+256];nv=int((tile!=255).sum());nt=int((tile==1).sum())
                                if nv:grid.writerow([y+dy,x+dx,nv,nt,100*nt/nv])
            summary=dict(crs=str(src.crs),threshold=threshold,pixel_area_m2=pixel_area,
                         valid_pixels=total,positive_pixels=positive,valid_m2=total*pixel_area,
                         predicted_m2=positive*pixel_area,method=method,config_sha256=inference.digest(configuration))
            (temp/'summary.json').write_text(json.dumps(summary,indent=2),'utf8')
            for name in ['prediction.tif','grid256.csv','summary.json']:os.replace(temp/name,output/name)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['config','input','output']:p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--method',choices=['spatial_conditional','simple_conditional'],default='spatial_conditional')
    p.add_argument('--models-dir',type=Path)
    a=p.parse_args();print(json.dumps(map_scene(a.config,a.input,a.output,a.method,a.models_dir),indent=2))
