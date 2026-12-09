def native_mask(whole, crops, policy, valid, minimum):
    import cv2
    import numpy as np

    alpha = policy["alpha"]
    prob = alpha * whole + (1 - alpha) * crops
    assert prob.shape == valid.shape and np.isfinite(prob).all()
    binary = (prob.astype("float64") >= policy["threshold"]) & valid
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype("uint8"), connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]
