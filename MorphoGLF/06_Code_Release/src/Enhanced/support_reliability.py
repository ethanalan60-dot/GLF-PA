"""Two support-only estimates of the mixing coefficient for context and fine boundary readouts."""
import numpy as np
def select(held,share):
    def iou(m,y,v):
        m=m&v;y=y&v;u=np.count_nonzero(m|y)
        return np.count_nonzero(m&y)/u if u else 1.0
    weights=list(dict.fromkeys([float(share),0.,.25,.5,.75,1.]))
    scores=[];votes=[]
    for s in held:
        a,b,y,v=s['near'],s['edge'],s['truth'],s['valid']
        if not v.any():continue
        means=[iou(((1-w)*a+w*b)>=.5,y,v) for w in weights]
        scores.append(means);ca=iou(a>=.5,y,v);cb=iou(b>=.5,y,v);votes.append(float(cb>ca)+.5*float(cb==ca))
    if not scores:return dict(vote=share,grid=share,votes=[],grid_means=[])
    means=np.mean(scores,axis=0)
    return dict(vote=(share+sum(votes))/(1+len(votes)),grid=weights[int(means.argmax())],votes=votes,grid_means=means.tolist(),grid_points=weights,omitted_images_without_valid_pixels=len(held)-len(votes))

