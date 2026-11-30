"""Score both archived AqUavplant predictions against the official multiclass ZIP."""
import argparse
import hashlib
import io
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    tiles = pd.read_csv(ROOT/"query.csv")
    assert len(tiles) == tiles.image_id.nunique() == 118
    with args.archive.open("rb") as stream:
        h=hashlib.sha256()
        for block in iter(lambda:stream.read(8<<20), b""):h.update(block)
    assert set(tiles.archive_sha256)=={h.hexdigest()}, "AqUavplant archive checksum mismatch"
    classes = pd.read_csv(ROOT/"classes.csv")
    by_class = np.zeros((3,32), dtype=np.int64)
    results = []
    reference = {name:pd.read_csv(ROOT/(name+"_counts.csv")).set_index("image_id") for name in ("source","adapted")}
    with zipfile.ZipFile(args.archive) as archive:
        for tile in tiles.itertuples():
            with Image.open(io.BytesIO(archive.read(tile.gt_member))) as image:
                label=np.asarray(image)
            target = label == 27
            if not target.any():by_class[0]+=np.bincount(label.ravel(),minlength=32)
            for j,name in enumerate(reference,1):
                with Image.open(ROOT/name/(tile.image_id+".png")) as im: mask=np.asarray(im)>0
                assert target.shape==mask.shape
                tp=int(np.count_nonzero(mask & target))
                fp=int(mask.sum())-tp
                fn=int(target.sum())-tp
                assert (tp,fp,fn)==tuple(reference[name].loc[tile.image_id,["tp","fp","fn"]])
                if not target.any():by_class[j]+=np.bincount(label[mask],minlength=32)
                results.append([tile.image_id,name,tile.site,tp,fp,fn,not target.any()])
    for values,col in zip(by_class,["reference_pixels","source_FP","adapted_FP"]):classes[col]=values
    classes.to_csv(args.output/"negative_class_confusion.csv",index=False)
    data=pd.DataFrame(results,columns=["image_id","model","site","tp","fp","fn","negative"])
    data.to_csv(args.output/"per_image.csv",index=False)
    for name,rows in data.groupby("model"):
        tp,fp,fn=rows[["tp","fp","fn"]].sum()
        neg=rows[rows.negative]
        print(name,"pooled IoU",tp/(tp+fp+fn),"negative triggers",sum(neg.fp>0),"/",len(neg))
if __name__=="__main__": main()
