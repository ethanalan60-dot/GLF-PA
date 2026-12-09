"""Calibrate small, isolated plant candidates on held-support predictions."""
import cv2,numpy as np

def components(d,thresh):
    p,g,l,n=[np.asarray(d[k],np.float32) for k in ('fixed','whole','local','agreement_memory')]
    v=np.asarray(d['valid'],bool);mx=np.maximum(g,l)
    base=(p>=thresh)&v
    # Keep labels on the analysis lattice and return a pixel index only for each eligible object.
    minpix=max(1,int(np.ceil(p.size*64/1024**2)));upper=p.size*.05
    out=[]
    for arm,bitmap in [('add',(mx>=.35)&v),('remove',base)]:
        cnt,labs,st,_=cv2.connectedComponentsWithStats(bitmap.astype('uint8'),connectivity=4)
        for obj in range(1,cnt):
            x,y,w,h,area=map(int,st[obj])
            if not minpix<=area<=upper:continue
            local=np.where(labs[y:y+h,x:x+w]==obj)
            indices=(y+local[0],x+local[1])
            if arm=='add' and base[indices].any():continue
            loc=np.ravel_multi_index(indices,p.shape)
            if arm=='add':
                loc=loc[mx.flat[loc]>=.40]
                if len(loc)<minpix:continue
            vals=[a.ravel()[loc] for a in (p,g,l,n,mx)]
            a,b,c,e,z=vals
            features=np.array([a.mean(),b.mean(),c.mean(),e.mean(),z.max(),(b-c).mean(),np.abs(b-c).mean(),
                               np.log(max(len(loc)/p.size,1e-8)),area/(w*h)])
            out.append((arm,loc,features))
    return out
def fit(records,threshold=.5):
    rows={'add':[],'remove':[]};tp=fp=fn=0
    for j,d in enumerate(records):
        v=d['valid'].astype(bool);y=d['truth'].astype(bool)&v;mask=(d['fixed']>=threshold)&v
        tp+=int((y&mask).sum());fp+=int((mask&~y).sum());fn+=int((y&~mask).sum())
        for arm,loc,f in components(d,threshold):
            rows[arm].append(dict(feature=f.tolist(),precision=float(y.ravel()[loc].mean()),tile=j,n=len(loc)))
    q=tp/max(tp+fp+fn,1)
    return dict(rows=rows,threshold=threshold,pixel_gain_cut=q/(1+q),analysis_size=list(records[0]['fixed'].shape))
def predict(model,record):
    threshold=model['threshold'];h,w=record['fixed'].shape
    stride=max(1,round(h/model['analysis_size'][0]));offset=stride//2
    low={k:record[k][offset::stride,offset::stride] for k in ('fixed','whole','local','agreement_memory','valid')}
    adds=np.zeros(low['fixed'].size,np.uint8);removes=np.zeros_like(adds);log=[]
    for arm,loc,f in components(low,threshold):
        training=model['rows'][arm]
        if len(training)<3:continue
        X=np.array([r['feature'] for r in training]);P=np.array([r['precision'] for r in training])
        scales=np.maximum(X.std(0),[.08,.12,.12,.08,.08,.11,.08,.65,.16])
        dist=np.mean(((X-f)/scales)**2,axis=1)
        weights=np.exp(-dist/.75)
        # Average the observed proportions, counting at most four votes per support image.
        owners=np.array([r['tile'] for r in training])
        for owner in np.unique(owners):
            sub=owners==owner;weights[sub]*=min(1.,4/max(weights[sub].sum(),1e-9))
        # Two votes in favour of retaining the anchor if matched support objects are scarce.
        prior=.20 if arm=='add' else .80
        precision=float((weights@P+2*prior)/(weights.sum()+2))
        cut=model['pixel_gain_cut']
        active=(precision>cut+.05) if arm=='add' else (precision<cut-.05)
        if active:(adds if arm=='add' else removes)[loc]=1
        log.append(dict(arm=arm,n=len(loc),precision=precision,active=bool(active)))
    aa=cv2.resize(adds.reshape(low['fixed'].shape),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
    rr=cv2.resize(removes.reshape(low['fixed'].shape),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
    aa&=np.maximum(record['whole'],record['local'])>=.40
    out=record['fixed'].copy()
    out[aa]=np.maximum(out[aa],threshold+.001)
    both=out.copy();both[rr]=np.minimum(both[rr],threshold-.001)
    return {'patch_add':out,'patch_both':both},log

