"""Fit the original shared prediction head on an explicit support roster; --check is CPU-only."""
from pathlib import Path
import argparse, json, sys, tempfile, shutil
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src/Enhanced'))
import inference
from support_boundary import edge_share

def inputs(path):
    raw=inference.read(path);rows=[];masks=[]
    for entry in raw['support']:
        row=dict(entry)
        for key in ['image','mask','valid']:
            row[key]=str((path.parent / row[key]).resolve())
            if inference.digest(row[key])!=row[key+'_sha256']:raise ValueError(f'{key} digest mismatch in {row["id"]}')
        with Image.open(row['mask']) as i:
            values=np.asarray(i.convert('L'))
        if not (np.isin(values,[0,1]).all() or np.isin(values,[0,255]).all()):
            raise ValueError('The domestic support format requires a binary mask and a separate valid footprint.')
        target=values>0
        with Image.open(row['valid']) as i:valid=np.asarray(i.convert('L'))>0
        with Image.open(row['image']) as i:
            if target.shape!=valid.shape or target.shape!=(i.height,i.width):raise ValueError('Native grids differ.')
        masks.append((target,valid))
        row.update(valid_mask=row['valid'],split='train')
        rows.append(row)
    if len(set(r['id'] for r in rows))!=len(rows) or len(rows)!=raw['K']:raise ValueError('Support roster mismatch.')
    return raw,rows,edge_share(masks)

def binary_training_copy(row, directory):
    """The study stores positive target pixels as 255 in the dataset and 1 in the training engine."""
    with Image.open(row['mask']) as im:
        target=(np.asarray(im.convert('L'))>0).astype(np.uint8)
    path=directory/(row['id']+'.png')
    Image.fromarray(target).save(path)
    return dict(row,mask=str(path),mask_sha256=inference.digest(path))

def fit(roster,output,models_dir=None):
    raw,rows,f=inputs(roster)
    sys.path.insert(0,str(ROOT/'src/Training'))
    sys.path.insert(0,str(models_dir or ROOT/'src/GLF-PA_v1.0.1/models'))
    import decoder_engine as engine
    import dinov3_encoder as encoder
    from ridge import fit_ridge
    output.mkdir(parents=True,exist_ok=False)
    backbone=encoder.encoder('cuda')
    with tempfile.TemporaryDirectory(dir=output) as temp:
        temp=Path(temp);bundles=[]
        rows=[binary_training_copy(row,temp) for row in rows]
        for r in rows:
            with Image.open(r['image']) as image:rgb=np.asarray(image.convert('RGB'))
            h,w=rgb.shape[:2];windows=encoder.windows_for_size(h,w)
            with torch.inference_mode():
                features=torch.stack([encoder.features(backbone,rgb[y:Y,x:X]).cpu().half() for y,Y,x,X in windows])
            bundle=dict(source_id=r['id'],image_sha256=r['image_sha256'],size=[h,w],windows=windows,features=features,
                        weights_sha256=backbone._iaps_encoder_metadata['weights_sha256'])
            torch.save(bundle,temp/(r['id']+'.pt'));bundles.append(bundle)
        del backbone
        fitdir=temp/'fit';fitdir.mkdir()
        engine.fit(bundles,rows,raw['seed'],raw['recipe'],fitdir)
        ids=[r['id'] for r in rows];arch=raw['recipe']['architecture']
        cfg=dict(K=raw['K'],checkpoint='head.pt',head_sha256=inference.digest(fitdir/'head.pt'),
                 support_ids=ids,support_edge_fraction=f,readout='spatial_conditional',head_architecture=arch,operating_threshold=.5)
        if arch=='linear':
            torch.save(fit_ridge(ids,{r['id']:r for r in rows},lambda ident:temp/(ident+'.pt')),fitdir/'ridge.pt')
            cfg.update(ridge_checkpoint='ridge.pt',ridge_sha256=inference.digest(fitdir/'ridge.pt'))
        (fitdir/'configuration.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False),'utf8')
        for item in fitdir.iterdir():
            if item.is_file():shutil.move(str(item),str(output/item.name))
    return cfg

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--roster',required=True,type=Path);p.add_argument('--output',type=Path);p.add_argument('--models-dir',type=Path)
    p.add_argument('--check',action='store_true',help='Verify RGB/mask/valid bindings, native dimensions and pooled f without fitting.')
    a=p.parse_args()
    if a.check:
        r,rows,f=inputs(a.roster);print(json.dumps(dict(K=len(rows),seed=r['seed'],support_edge_fraction=f),indent=2))
    elif a.output:print(json.dumps(fit(a.roster,a.output,a.models_dir),indent=2))
    else:p.error('Specify --check or a new --output directory.')
