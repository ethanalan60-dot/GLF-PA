"""Fraction of purchased plant area unresolved by a global token, from disk opening at its half width."""
import cv2,numpy as np

def share(records):
    lost=0;total=0
    for target,valid in records:
        v=np.asarray(valid,bool);fg=np.asarray(target,bool)&v;total+=int(fg.sum());bg=(~fg)&v
        if not fg.any() or not bg.any():continue
        r=np.sqrt(v.shape[0]*v.shape[1])/(2*37)
        to_bg=cv2.distanceTransform((~bg).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        core=fg&(to_bg>r)
        if not core.any():
            lost+=int(fg.sum());continue
        to_core=cv2.distanceTransform((~core).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        lost+=int(np.sum(fg&(to_core>r)))
    return lost/max(1,total)
