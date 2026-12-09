"""Architecture-conditional combination of discriminatively and quadratically estimated foreground fractions."""
import numpy as np
def scores(simple,spatial,ridge,architecture):
    if architecture not in ('linear','mlp'):raise ValueError('unsupported supervised head architecture')
    avg=lambda p:(p+ridge)*.5
    use=architecture=='linear'
    return dict(simple_conditional=avg(simple) if use else simple,spatial_conditional=avg(spatial) if use else spatial,
                simple_always=avg(simple),spatial_always=avg(spatial),simple=simple,spatial=spatial,ridge=ridge)

THRESHOLDS=(.5,.30,.35,.40,.45,.55,.60,.65,.70,.75,.80)
def threshold(held,field):
    counts=np.zeros((len(THRESHOLDS),3),np.int64)
    for r in held:
        y=r['truth']&r['valid'];v=r['valid'];p=r[field]
        for j,t in enumerate(THRESHOLDS):
            m=(p>=t)&v;tp=int(np.count_nonzero(m&y))
            counts[j]+=(tp,int(np.count_nonzero(m))-tp,int(np.count_nonzero(y))-tp)
    score=counts[:,0]/counts.sum(1).clip(min=1)
    return dict(selected=THRESHOLDS[int(score.argmax())],thresholds=list(THRESHOLDS),iou=list(map(float,score)),counts=counts.tolist())
