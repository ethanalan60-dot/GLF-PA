"""Estimate view choice and within-image voting strength from held-out predictions of purchased supports."""
import numpy as np
import cv2

# First entry is the otherwise matched baseline. At a tie, prefer it.
ACTIONS=((0.,0.),(0.,1.),(.5,0.),(1.,0.),(-.5,0.),(-1.,0.),(.5,1.),(-.5,1.))
def propose(d,a):
    route,vote=a;base=d['fixed'];amount=abs(route)
    endpoint=d['local'] if route>=0 else d['whole']
    return (1-amount)*(base+vote*(d['agreement_memory']-base))+amount*endpoint
def split_grid(d):
    h,w=d['fixed'].shape
    for yy in np.array_split(np.arange(h),4):
        for xx in np.array_split(np.arange(w),4):
            sl=np.s_[yy[0]:yy[-1]+1,xx[0]:xx[-1]+1]
            yield sl
def descriptor(d,v):
    # Observed foreground fraction, occupied boundary length, strongest view asymmetry and entropy.
    g,l,b=(d[n] for n in ('whole','local','fixed'))
    m=(b>=.5)
    boundary=(m[:,1:]!=m[:,:-1]) & v[:,1:] & v[:,:-1]
    return np.array([np.sqrt(m[v].mean()),np.sqrt(np.mean(boundary)),np.mean(l[v]-g[v]),np.mean(np.abs(l[v]-g[v])),np.mean(4*b[v]*(1-b[v]))])
def fit(records,threshold=.5):
    """Each training item must be a held-support prediction and its native/reference sample on a common lattice."""
    features=[];counts=[];owners=[]
    for owner,d in enumerate(records):
        for sl in split_grid(d):
            c={k:np.asarray(x[sl],dtype=np.float32) for k,x in d.items() if k in ['whole','local','fixed','agreement_memory']}
            v=np.asarray(d['valid'][sl],bool);y=np.asarray(d['truth'][sl],bool)&v
            if v.sum()<16:continue
            features.append(descriptor(c,v));owners.append(owner)
            counts.append([(int(np.sum((p>=threshold)&y)),int(np.sum((p>=threshold)&v&~y)),int(np.sum(y))) for p in (propose(c,a) for a in ACTIONS)])
    if not counts:raise ValueError('No valid support regions')
    counts=np.array(counts,dtype=float);pooled=counts.sum(0)
    jac=pooled[:,0]/np.maximum(pooled[:,1]+pooled[:,2],1)
    global_action=int(jac.argmax());q=jac[global_action]
    utility=counts[:,:,0]-q*counts[:,:,1]
    # Scale to per-region units shared across support tiles (all use one common analysis resolution).
    utility-=utility[:,0:1].copy()
    f=np.array(features)
    return dict(analysis_height=int(records[0]['fixed'].shape[0]),feature=f.tolist(),scale=np.maximum(f.std(0),[.12,.025,.04,.05,.08]).tolist(),utility=utility.tolist(),owner=owners,global_action=global_action,threshold=threshold)
def predict(model,record):
    """The input record has whole, local, fixed, agreement_memory and valid; it never requires target masks."""
    h,w=record['fixed'].shape
    coeff=np.zeros((4,4,len(ACTIONS)),np.float32)
    F=np.array(model['feature']);scale=np.array(model['scale']);U=np.array(model['utility'])
    for j,sl in enumerate(split_grid(record)):
        y,x=divmod(j,4);c={n:record[n][sl] for n in ['whole','local','fixed','agreement_memory']};v=record['valid'][sl].astype(bool)
        if v.sum()<16:coeff[y,x,model['global_action']]=1;continue
        # Similar regions are weighted by their observed image statistics. Four support-region
        # equivalents of global average utility stabilize sparse appearances.
        stride=max(1,round(h/model['analysis_height']));off=stride//2;sample=np.s_[off::stride,off::stride]
        desc=descriptor({key:value[sample] for key,value in c.items()},v[sample]);weights=np.exp(-.5*np.mean(((F-desc)/scale)**2,axis=1))
        action=int((weights@U+4*U.mean(0)).argmax())
        coeff[y,x,action]=1
    # Interpolate decisions to suppress seams at 4 x 4 region boundaries.
    smoothed=cv2.resize(coeff,(w,h),interpolation=cv2.INTER_LINEAR)
    regional=np.zeros((h,w),np.float32)
    for j,a in enumerate(ACTIONS):regional+=smoothed[:,:,j]*propose(record,a)
    return {'support_constant':propose(record,ACTIONS[model['global_action']]),'support_regional':regional}

