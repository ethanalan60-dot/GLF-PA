"""Assign an isolated multiview proposal once to the eligible core with greatest overlap."""
import cv2,numpy as np
def isolated_proposal_scores(global_prob,local_prob,native_mask,valid,regions,core_size=256,
                             min_pixels=64,threshold=.35):
    maximum=np.maximum(global_prob,local_prob).astype('float32')
    assert maximum.shape==valid.shape==native_mask.shape
    n,labels,stats,_=cv2.connectedComponentsWithStats(((maximum>=threshold)&valid).astype('uint8'),connectivity=4)
    seen=np.bincount(labels[native_mask&valid],minlength=n)>0
    candidates=np.flatnonzero((~seen)&(np.arange(n)>0)&(stats[:,4]>=min_pixels))
    scores=np.zeros(len(regions))
    if len(candidates) and len(regions):
        cover=np.stack([np.bincount(labels[y:y+core_size,x:x+core_size].ravel(),minlength=n)[candidates] for y,x in regions])
        weights=np.bincount(labels.ravel(),weights=maximum.ravel(),minlength=n)[candidates]/stats[candidates,4]
        eligible=cover.max(axis=0)>0
        np.add.at(scores,cover[:,eligible].argmax(axis=0),weights[eligible])
    return scores

