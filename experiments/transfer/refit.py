"""Refit the K16 GLF-PA head at the source location of the AqUavplant split."""
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"models"))
import dinov3_encoder as encoder
import decoder_engine as decoder
from native_mask import native_mask

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"outputs/refit")
    args=p.parse_args()
    output=args.output
    output.mkdir(exist_ok=True,parents=True)
    with (HERE/"images.csv").open(encoding="utf-8-sig") as f:
        images={r["image_id"]:r for r in csv.DictReader(f)}
    split=json.loads((HERE/"target_split.json").read_bytes())["AqUavplant"]
    assert len(split["support"])==16 and len(split["query"])==118
    assert not {images[i]["location"] for i in split["support"]}&{images[i]["location"] for i in split["query"]}
    plan=json.loads((HERE.parent/"teacher/plan.json").read_bytes())
    config=next(j["config"] for j in plan["jobs"] if j["primary"] and j["K"]==16 and j["species"]=="凤眼莲")
    with (HERE/"query.csv").open(encoding="utf-8-sig") as f:
        expected=next(csv.DictReader(f))["archive_sha256"]
    assert encoder.sha256(args.archive)==expected
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=True
    model=encoder.encoder("cuda")
    with zipfile.ZipFile(args.archive) as archive:
        def features(i):
            row=images[i]
            file=output/"images"/(i+".jpg")
            file.parent.mkdir(exist_ok=True)
            content=archive.read(row["image_member"])
            assert hashlib.sha256(content).hexdigest()==row["image_sha256"]
            file.write_bytes(content)
            record=dict(id=i,image=str(file),image_sha256=row["image_sha256"])
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            bundle,_,_=encoder.build_or_read_cache(record,model,output/"features")
            return record,bundle
        if not (output/"head.pt").exists():
            support=[];records=[]
            for i in split["support"]:
                record,bundle=features(i)
                with Image.open(io.BytesIO(archive.read(images[i]["gt_member"]))) as im:
                    y=(np.asarray(im)==27).astype("uint8")
                assert list(y.shape)==bundle["size"]
                mask=output/"images"/(i+"_label.png")
                valid=output/"images"/(i+"_valid.png")
                Image.fromarray(y).save(mask)
                Image.fromarray(np.full_like(y,255)).save(valid)
                record.update(split="train",mask=str(mask),mask_sha256=encoder.sha256(mask),
                    valid_mask=str(valid),valid_sha256=encoder.sha256(valid))
                support.append(bundle);records.append(record)
            torch.backends.cuda.matmul.allow_tf32=True
            torch.backends.cudnn.allow_tf32=True
            decoder.fit(support,records,731,config,output)
        head,mean,std,cfg,info=decoder.load_checkpoint(output/"head.pt")
        assert info["training_ids"]==split["support"] and info["seed"]==731 and cfg==decoder.resolve_config(config)
        for i in split["query"]:
            _,bundle=features(i)
            torch.backends.cuda.matmul.allow_tf32=True
            torch.backends.cudnn.allow_tf32=True
            z=decoder.predict(bundle,head,mean,std,cfg)
            whole,local=(z[k].astype(np.float16).astype(np.float32) for k in ("whole","crops"))
            valid=np.ones(bundle["size"],bool)
            mask=native_mask(whole,local,{"alpha":.5,"threshold":.5},valid,256)
            dest=output/"predictions"/(i+".png")
            dest.parent.mkdir(exist_ok=True)
            Image.fromarray(mask.astype("uint8")*255).save(dest)

if __name__=="__main__": main()
