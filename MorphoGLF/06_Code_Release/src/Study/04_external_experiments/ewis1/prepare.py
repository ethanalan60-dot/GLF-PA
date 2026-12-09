"""EWIS1 external transfer. Image-only tiling and DINOv3 feature preparation."""
from pathlib import Path
import collections,csv,hashlib,io,json,math,os,re,sys,time,zipfile
import cv2,numpy as np,torch
from PIL import Image
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
DATA=PROJECT/'AIA_Enhancement/01_datasets/ewis1'
sys.path.insert(0,str(PROJECT/'开源发布_20261130/GLF-PA/models'))
import decoder_engine as engine
import dinov3_encoder as encoder
SOURCE='https://data.mendeley.com/datasets/6j5pxgf437/1'
def write_json(name,obj):
 engine.atomic_json(HERE/name,obj)
def registry():
 masks=json.loads((DATA/'masks.zip.index.json').read_text('utf8'))
 images=[i for i in json.loads((DATA/'images_remote_central_names.json').read_text('utf8')) if i.casefold().endswith('.png')]
 im={Path(n).stem:n for n in images};gt={Path(r['name']).stem:r['name'] for r in masks}
 assert len(im)==len(gt)==88 and set(im)==set(gt)
 rows=[]
 for i in sorted(im):
  date=re.search(r'(20[0-9]{6})',i).group(1)
  group=i.rsplit('_',1)[0]
  crop=next((x for x in ['Maize','Sorghum'] if x.casefold() in i.casefold()),'unspecified')
  rows.append(dict(id=i,image=im[i],mask_member=gt[i],date=date,acquisition_code=group,crop_in_filename=crop))
 return rows
def geometry(h,w):
 H,W=round(.4*h),round(.4*w);T=600
 def one(n):
  assert n>=T
  ntiles=math.ceil(n/T);starts=np.rint(np.linspace(0,n-T,ntiles)).astype(int)
  cuts=[0]+[round((a+b+T)/2) for a,b in zip(starts[:-1],starts[1:])]+[n]
  return [(int(s),int(a),int(b)) for s,a,b in zip(starts,cuts[:-1],cuts[1:])]
 boxes=[(y,x,a,b,c,d) for y,a,b in one(H) for x,c,d in one(W)]
 seen=np.zeros((H,W),np.uint8)
 for y,x,a,b,c,d in boxes:assert y<=a<b<=y+T and x<=c<d<=x+T;seen[a:b,c:d]+=1
 assert np.all(seen==1)
 return (H,W),boxes
def windows():
 return [[0,600,0,600]]+[[y,y+375,x,x+375] for y in [0,225] for x in [0,225]]+[[y,y+225,x,x+225] for y in [0,188,375] for x in [0,188,375]]
def freeze_geometry():
 rows=registry()
 fp=HERE/'external_roster.csv'
 body=io.StringIO(newline='');w=csv.DictWriter(body,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 if fp.is_file():assert fp.read_bytes()==body.getvalue().encode('utf8')
 else:fp.write_bytes(body.getvalue().encode('utf8'))
 groups=collections.Counter(r['acquisition_code'] for r in rows);crops=collections.Counter(r['crop_in_filename'] for r in rows)
 spec=dict(dataset='EWIS1 v1, Genze, Grieb & Grimm (2026), DOI 10.17632/6j5pxgf437.1, CC BY 4.0',source=SOURCE,cohort='All 88 images with a deposited set of ground-truth masks, grouped by the published filename prefix without image serial number. All groups held out together. EWIS1 labels excluded from model fitting, selection and image preprocessing.',n_images=len(rows),groups=groups,crop_names_from_filenames=crops,dates=sorted({r['date'] for r in rows}),geometry='RGB is resized by area averaging to 0.4 native width and height, rounded to the nearest pixel, to approximately match the nominal training ground sampling distance (1 mm EWIS1 and 2.5 mm WeedsGalore). The resized image receives a minimum number of 600 × 600 tiles in each dimension that covers the entire image, with uniformly spaced rounded starting positions. Overlapping pixels belong to the closest tile center (cuts halfway between centers).',windows=windows(),roster_sha256=engine.sha(fp),evaluation='Use nearest-exact resizing of predicted bitmaps onto the native reference raster. Report pooled pixel IoU, each group, each support draw, per-image weed cover error and crop-pixel false positive fraction. Native ground sampling distances are approximate, so percentage-point cover difference is primary for area error.',gt_legend='Publisher: crop RGB 31,119,180; weed RGB 255,127,14; transparent background. If exported edges contain intermediate colors, foreground = alpha >= 128; classify nontransparent samples by nearest of the two published RGB colors (Euclidean RGB). Record exact-color and alpha counts.')
 target=HERE/'geometry_roster_protocol.json'
 if target.exists():assert json.loads(target.read_text('utf8'))==spec
 else:write_json(target.name,spec)
 return rows
@torch.inference_mode()
def prepare():
 rows=freeze_geometry();start=time.time()
 if not (DATA/'acquired.json').is_file():raise RuntimeError('Hashed original RGB archive not yet complete')
 version=json.loads((DATA/'acquired.json').read_text('utf8'));assert version['mask_pixels_read']==0
 model=encoder.encoder('cuda');torch.set_num_threads(3);cv2.setNumThreads(2)
 ws=windows();manifest=[]
 bg=HERE/'features';bg.mkdir(exist_ok=True)
 with zipfile.ZipFile(DATA/'images.zip') as archive:
  for j,row in enumerate(rows):
   i=row['id'];raw=archive.read(row['image']);digest=hashlib.sha256(raw).hexdigest()
   with Image.open(io.BytesIO(raw)) as im:
    rgb=np.asarray(im.convert('RGB'))
   h,w=rgb.shape[:2];(H,W),boxes=geometry(h,w);reduced=cv2.resize(rgb,(W,H),interpolation=cv2.INTER_AREA)
   dst=bg/i;dst.mkdir(exist_ok=True)
   rgbfile=dst/'matched_rgb.png'
   if not rgbfile.exists():Image.fromarray(reduced).save(rgbfile)
   for k,(y,x,a,b,c,d) in enumerate(boxes):
    fp=dst/f't{k:02d}.pt'
    if not fp.exists():
     tile=reduced[y:y+600,x:x+600];items=[]
     for s in range(0,len(ws),5):
      batch=torch.cat([encoder.preprocess(tile[u:U,v:V],'cuda') for u,U,v,V in ws[s:s+5]])
      with torch.autocast('cuda',dtype=torch.bfloat16):feat=model.forward_features(batch)[:,model.num_prefix_tokens:]
      items.append(feat.cpu().half())
     z=torch.cat(items);assert tuple(z.shape)==(14,1369,1024) and z.isfinite().all()
     tmp=fp.with_suffix('.tmp');torch.save(dict(features=z,windows=ws,size=[600,600],image_sha256=digest,source_id=i,tile=k),tmp);tmp.replace(fp)
   manifest.append(dict(id=i,src_sha256=digest,original_height=h,original_width=w,processed_height=H,processed_width=W,boxes=boxes,views=14))
   write_json('input_progress.json',dict(done=j+1,of=len(rows),current=i,seconds=time.time()-start));print(j+1,i,h,w,len(boxes),flush=True)
 write_json('input_manifest.json',manifest);write_json('input_completion.json',dict(images=len(rows),tiles=sum(len(m['boxes']) for m in manifest),encoder=model._iaps_encoder_metadata,seconds=time.time()-start,source_labels_decoded=0))
if __name__=='__main__':
 if '--registry' in sys.argv:freeze_geometry()
 else:prepare()
