"""Support size relative to a whole-view token; applies the same formula to every crop and species."""
import cv2,numpy as np

def edge_share(records):
    """Fraction of visible positive support pixels within half a global-token width of observed background.

    Each item is (native target mask, valid mask). Invalid pixels and area outside the image cannot
    create a boundary. Foreground-only images without any observed background have zero edge area.
    """
    edge=0;total=0
    for target,valid in records:
        v=np.asarray(valid,bool);fg=np.asarray(target,bool)&v
        total+=int(fg.sum())
        if not (v&~fg).any() or not fg.any():continue
        known_bg=v&~fg
        distance=cv2.distanceTransform((~known_bg).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        radius=np.sqrt(v.shape[0]*v.shape[1])/(2*37)
        edge+=int(np.sum(fg&(distance<=radius)))
    return edge/max(total,1)

def blend(near, boundary, share):
    return np.clip((1-share)*near+share*boundary,0,1)

