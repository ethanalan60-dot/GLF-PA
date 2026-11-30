"""Construct equal-error boundary and clustered targets on the student supervision grid."""
from collections import deque
from pathlib import Path
import argparse, hashlib, json
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

def require(condition, message):
    if not condition: raise ValueError(message)

def soft(mask):
    return cv2.resize(mask.astype('float32'), (320,320), interpolation=cv2.INTER_AREA)

def subseed(namespace, master, *ids):
    raw=json.dumps([namespace,master,*ids],ensure_ascii=False,separators=(',',':')).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],'big')

def dispersed(mask,n,rng):
    coords=np.argwhere(mask);order=rng.permutation(len(coords));chosen=np.zeros(mask.shape,bool);record=[]
    for distance in (4,2,1):
        picked=0
        if chosen.any():
            free=ndi.distance_transform_edt(~chosen)>=distance
        else:free=np.ones(mask.shape,bool)
        offsets=[(y,x) for y in range(1-distance,distance) for x in range(1-distance,distance) if x*x+y*y<distance*distance]
        total=int(chosen.sum())
        for j in order:
            if total>=n:break
            y,x=map(int,coords[j])
            if not free[y,x]:continue
            chosen[y,x]=True;total+=1;picked+=1
            for dy,dx in offsets:
                yy,xx=y+dy,x+dx
                if 0<=yy<mask.shape[0] and 0<=xx<mask.shape[1]:free[yy,xx]=False
        record.append([distance,picked])
        if total==n:break
    require(chosen.sum()==n,'dispersal capacity')
    return chosen,record
def cluster(mask,n,rng):
    lab,count=ndi.label(mask);chosen=np.zeros(mask.shape,bool)
    if n==0:return chosen,0
    sizes=np.bincount(lab.ravel());sizes[0]=0
    order=sorted(range(1,count+1),key=lambda k:(-sizes[k],k))
    remaining=n;used=0
    for k in order:
        if not remaining:break
        points=np.argwhere(lab==k);used+=1
        if len(points)<=remaining:
            chosen[lab==k]=True;remaining-=len(points);continue
        y,x=points[rng.integers(len(points))];queue=deque([(int(y),int(x))])
        seen={(int(y),int(x))}
        offsets=[(-1,0),(0,1),(1,0),(0,-1)]
        rng.shuffle(offsets)
        while remaining and queue:
            y,x=queue.popleft();chosen[y,x]=True;remaining-=1
            for dy,dx in offsets:
                yy,xx=y+dy,x+dx
                if 0<=yy<mask.shape[0] and 0<=xx<mask.shape[1] and lab[yy,xx]==k and (yy,xx) not in seen:
                    queue.append((yy,xx));seen.add((yy,xx))
    require(not remaining,'cluster capacity')
    return chosen,used
def pattern(err,band):
    n=int(err.sum());lab,nc=ndi.label(err)
    sizes=np.bincount(lab.ravel())[1:]
    pts=np.argwhere(err)
    return dict(error_cells=n,components=nc,largest_share=float(sizes.max()/n) if n else None,
                in_boundary_share=float((err&band).sum()/n) if n else None,
                mean_nearest_grid=float(cKDTree(pts).query(pts,k=2)[0][:,1].mean()) if n>1 else None)
def targets(i,h,t,v):
    H=soft(h&v);T=soft(t&v);V=soft(v)
    full=soft(~v)==0;valid=V>0;ref=H>=.5
    fg=full&(H==1);bg=full&(H==0);mixed=full&~(fg|bg)
    fn=ref&~(T>=.5)&valid;fp=~ref&(T>=.5)&valid
    spacing=(v.shape[0]/H.shape[0],v.shape[1]/H.shape[1])
    def distance(a):
        return ndi.distance_transform_edt(a,sampling=spacing) if (~a).any() else np.full(a.shape,np.inf)
    # Distance to opposite-class valid cell; padding/void cannot generate a boundary.
    df=distance(~((~ref)&valid));db=distance(~(ref&valid));dist=np.where(ref,df,db)
    for band in (8,):
        d=dist<=band
        n=min(int(fn.sum()), int((fg & d).sum()))
        m=min(int(fp.sum()), int((bg & d).sum()))
        def rng(name):return np.random.default_rng(subseed(name,2026112302,i,band))
        bn,bn_rel=dispersed(fg&d,n,rng('boundary_FN'));bp,bp_rel=dispersed(bg&d,m,rng('boundary_FP'))
        cn,cn_used=cluster(fg,n,rng('cluster_FN'));cp,cp_used=cluster(bg,m,rng('cluster_FP'))
        B=H.copy();C=H.copy();B[bn]=0;B[bp]=1;C[cn]=0;C[cp]=1

        assert np.sum((B>=.5) & ~ref & valid)==np.sum((C>=.5) & ~ref & valid)==m
        assert np.sum((B<.5) & ref & valid)==np.sum((C<.5) & ref & valid)==n
        return H,T,B,C

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('image_id','human','teacher','valid','output'):p.add_argument(arg)
    a=p.parse_args()
    def load(name):
        with Image.open(name) as im:return np.array(im.convert('L'))>0
    H,T,B,C=targets(a.image_id,load(a.human),load(a.teacher),load(a.valid))
    np.savez_compressed(a.output,H=H,T=T,B=B,C=C)
