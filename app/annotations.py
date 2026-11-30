"""X-AnyLabeling polygons for a binary pixel mask, including interior holes."""
import json
from pathlib import Path

import cv2
import numpy as np


def simple_parts(binary, left, top):
    # X-AnyLabeling polygons have one ring. Partition only pieces that contain a
    # hole. Disjoint pixel ranges share a group ID and rasterize without filling holes.
    todo = [(binary, left, top)]
    while todo:
        part, x, y = todo.pop()
        contours, tree = cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if tree is None:
            continue
        if np.any(tree[0, :, 3] >= 0):
            h, w = part.shape
            if w >= h:
                cut = w // 2
                todo.extend([(part[:, cut:], x + cut, y), (part[:, :cut], x, y)])
            else:
                cut = h // 2
                todo.extend([(part[cut:], x, y + cut), (part[:cut], x, y)])
            continue
        for contour in contours:
            pts = (contour.reshape(-1, 2) + [x, y]).tolist()
            # Preserve isolated pixels and one-pixel-wide tips after brush edits.
            # X-AnyLabeling's mask exporter truncates these sub-pixel coordinates.
            if len(pts) < 3:
                px, py = pts[0]
                if len(pts) == 1:
                    pts.append([px + 0.25, py])
                pts.append([px, py + 0.25])
            yield pts


def write_annotation(path, image_name, binary, species, provenance=None):
    binary = np.ascontiguousarray(binary, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    shapes = []
    for group in range(1, count):
        x, y, w, h, _ = map(int, stats[group])
        part = (labels[y:y+h, x:x+w] == group).astype(np.uint8)
        for points in simple_parts(part, x, y):
            shapes.append({"label": species, "points": points, "shape_type": "polygon",
                           "group_id": group, "flags": {}, "description": "GLF-PA"})
    h, w = binary.shape
    payload = {"version": "4.2.1", "flags": {}, "shapes": shapes, "imagePath": image_name,
               "imageData": None, "imageHeight": h, "imageWidth": w}
    if provenance is not None:
        payload["glf_pa"] = provenance
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
