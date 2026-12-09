"""Audit the deposited RGB mask palette and correct the crop-only false-positive denominator.
The sealed prediction arrays, original scorer and weed endpoints are retained exactly.
"""
from pathlib import Path
import cv2,numpy as np,pandas as pd,io,zipfile,json,hashlib
from PIL import Image
from prepare import DATA,HERE,registry,write_json,engine
from score import compression,reduce_native
from predict import ARMS,SEEDS
S=HERE/'scores';C=S/'crop_definition_corrected';C.mkdir(exist_ok=True)
def main():
 assert (HERE/'score_completion.json').exists()
 d=pd.read_csv(S/'images.csv.gz').set_index(['id','seed','method'],verify_integrity=True);roster=registry();audit=[];rows=[]
 cases={min(r['id'] for r in roster if r['crop_in_filename']==crop) for crop in ['Maize','Sorghum']}
 with zipfile.ZipFile(DATA/'masks.zip') as archive:
  for row in roster:
   i=row['id'];info=json.loads((S/i/'done.json').read_text('utf8'))
   with Image.open(io.BytesIO(archive.read(row['mask_member']))) as im:
    assert im.mode=='RGB', (i,im.mode);hist=im.getcolors(maxcolors=256);assert hist is not None
    h={tuple(rgb):int(n) for n,rgb in hist};assert set(h).issubset({(0,0,0),(31,119,180),(255,127,14)}),(i,h)
    native=np.asarray(im);raw_h,raw_w=native.shape[:2];crop=native[:,:,0]==31
   ncrop=h.get((31,119,180),0);nweed=h.get((255,127,14),0);nbg=h.get((0,0,0),0)
   assert nweed==info['weed'] and ncrop+nbg==info['crop'] and h.get((0,0,0),0)==info['non_exact_rgb_visible'] and info['partially_transparent']==0
   # With this exhaustive palette, the original orange-vs-non-orange weed mask is identical
   # pixel by pixel. Only opaque black RGB background was misclassified as crop.
   folder=HERE/'outputs'/i;sz=np.asarray(Image.open(folder/f's{SEEDS[0]}_whole.png')).shape;_,sx=compression(sz[1],raw_w);_,sy=compression(sz[0],raw_h)
   c=reduce_native(crop,sy,sx);assert c.sum()==ncrop
   for s in SEEDS:
    for arm in ARMS:
     m=np.asarray(Image.open(folder/f's{s}_{arm}.png')).astype(bool);fp=int(np.sum(c,where=m,dtype=np.int64));orig=d.loc[(i,s,arm)]
     assert orig.target_pixels==nweed and orig.crop_pixels==ncrop+nbg and 0<=fp<=orig.crop_fp
     rows.append((i,s,arm,ncrop,fp,int(orig.crop_pixels),int(orig.crop_fp)))
   if i in cases:
    out=C/'cases'/i;out.mkdir(exist_ok=True,parents=True);box=np.s_[raw_h//2-750:raw_h//2+750,raw_w//2-750:raw_w//2+750]
    Image.fromarray(crop[box]).save(out/'reference_crop_center1500.png')
    assert np.array_equal(np.asarray(Image.open(S/i/'reference_weed_center1500.png')).astype(bool),native[:,:,0][box]==255)
   audit.append(dict(id=i,mode='RGB',native_width=raw_w,native_height=raw_h,black_background=nbg,blue_crop=ncrop,orange_weed=nweed,opaque_pixels=raw_h*raw_w,transparent_pixels=0,original_weed_complete_pixel_identity=True))
 corrected=pd.DataFrame(rows,columns=['id','seed','method','crop_pixels','crop_fp','original_crop_pixels_including_background','original_crop_fp_including_background']).set_index(d.index.names)
 assert len(corrected)==len(d)==88*len(SEEDS)*len(ARMS);original_digest=engine.sha(S/'images.csv.gz');d['crop_fp']=corrected.crop_fp;d['crop_pixels']=corrected.crop_pixels
 corrected.to_csv(C/'per_image_crop_audit.csv.gz');pd.DataFrame(audit).to_csv(C/'raw_mask_palette.csv',index=False)
 f=d.reset_index();f.to_csv(C/'images.csv.gz',index=False);noncrop=['tp','fp','fn','target_pixels','prediction_pixels','valid_pixels','cover_error_pp','cover_abs_pp']
 orig=pd.read_csv(S/'images.csv.gz').set_index(['id','seed','method']).sort_index()
 assert d.sort_index()[noncrop].equals(orig[noncrop])
 def by(cols):
  g=f.groupby(cols)[['tp','fp','fn','crop_fp','crop_pixels','target_pixels','prediction_pixels','valid_pixels']].sum();g['IoU_pct']=100*g.tp/(g.tp+g.fp+g.fn);g['recall_pct']=100*g.tp/g.target_pixels;g['precision_pct']=100*g.tp/g.prediction_pixels;g['crop_fpr_pct']=100*g.crop_fp/g.crop_pixels;g['mean_absolute_tile_cover_error_pp']=f.groupby(cols).cover_abs_pp.mean();g['images']=f.groupby(cols).size();return g
 for name,cols in [('by_draw',['seed','method']),('by_group',['acquisition_code','seed','method']),('by_date',['date','seed','method']),('by_crop_named',['crop_in_filename','seed','method']),('by_project_crop',['project_crop','seed','method']),('by_field',['field','seed','method'])]:by(cols).to_csv(C/(name+'.csv'))
 dg=by(['seed','method']);dg.groupby('method')[['IoU_pct','recall_pct','precision_pct','crop_fpr_pct','mean_absolute_tile_cover_error_pp']].agg(['mean','std']).to_csv(C/'draw_summary.csv')
 q=pd.read_csv(S/'by_draw.csv').set_index(['seed','method'])[['crop_fp','crop_pixels','crop_fpr_pct']].join(dg[['crop_fp','crop_pixels','crop_fpr_pct']],lsuffix='_published_legend_decode',rsuffix='_blue_crop_only')
 q.to_csv(C/'before_after_crop_FPR.csv');raw=pd.DataFrame(audit)
 engine.atomic_json(C/'completion.json',dict(images=len(audit),all_original_masks_RGB=True,raw_black_background_pixels=int(raw.black_background.sum()),raw_blue_crop_pixels=int(raw.blue_crop.sum()),raw_orange_weed_pixels=int(raw.orange_weed.sum()),primary_weed_masks_identical_for_images=len(audit),all_5016_weed_iou_and_cover_rows_unchanged=True,original_full_results_sha256=original_digest,original_scorer_sha256=engine.sha(HERE/'score.py'),primary_weed_source='scores/by_draw.csv',corrected_crop_source='scores/crop_definition_corrected/by_draw.csv',paired_decoder_comparison='scores/crop_definition_corrected/before_after_crop_FPR.csv',audit_source='scores/crop_definition_corrected/raw_mask_palette.csv',reason='Data repository described transparent background. Exhaustive native PNG palette audit found only black background, blue crop and orange weed in original RGB. Initial binary weed mask was exactly orange. Crop-specific endpoint requires blue pixels only. All signed model outputs remained unchanged.'))
if __name__=='__main__':main()
