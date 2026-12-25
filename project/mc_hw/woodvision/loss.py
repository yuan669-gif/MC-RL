"""Target matching and the log-wh YOLO loss for one box per cell."""
import math

import torch
from torch.nn import functional as F

from .model import decode_boxes, box_iou

STRIDES = (4, 8)


def _pixel_to_cell(cx, cy, stride):
    return int(math.floor(cx / stride)), int(math.floor(cy / stride))


def _representable(cx, cy, stride, gx, gy):
    return (-0.5 <= cx / stride - gx <= 1.5) and (-0.5 <= cy / stride - gy <= 1.5)


def _in_bounds(gx, gy, h, w):
    return 0 <= gx < w and 0 <= gy < h


def encode_target(box, cls, stride, gx, gy):
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    px = (cx / stride - gx + 0.5) / 2.0
    py = (cy / stride - gy + 0.5) / 2.0
    px = min(1 - 1e-4, max(1e-4, px))
    py = min(1 - 1e-4, max(1e-4, py))
    tx = math.log(px / (1 - px))
    ty = math.log(py / (1 - py))
    tw = min(5.0, max(-5.0, math.log(max(x2 - x1, 1e-3) / stride)))
    th = min(5.0, max(-5.0, math.log(max(y2 - y1, 1e-3) / stride)))
    return dict(box=[x1, y1, x2, y2], cls=int(cls), tx=tx, ty=ty, tw=tw, th=th)


def match_targets(labels, strides=STRIDES):
    """labels: list of target dicts (boxes [N,4], labels [N]) for B images.

    Each target uses the stride chosen by width (<16px -> stride 4, otherwise
    stride 8), then tries the other scale and adjacent cells as a collision
    fallback.  Returns cell matches and unmatched/collision counts.
    """
    matches = [dict(), dict()]
    unmatched = 0
    collisions = 0
    for b, target in enumerate(labels):
        boxes = target['boxes']
        classes = target['labels']
        n = min(len(boxes), len(classes))
        order = sorted(range(n), key=lambda i: float(
            (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])), reverse=True)
        for i in order:
            box = boxes[i]
            x1, y1, x2, y2 = [float(v) for v in box]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            width, height = x2 - x1, y2 - y1
            primary = 0 if width < 16.0 else 1
            scales = (primary, 1 - primary)
            p_st = strides[primary]
            p_gx, p_gy = _pixel_to_cell(cx, cy, p_st)
            if (b, p_gy, p_gx) in matches[primary]:
                collisions += 1
            candidates = []
            # central cell of each scale first
            for s in scales:
                st = strides[s]
                gx, gy = _pixel_to_cell(cx, cy, st)
                # height/width of the output grid are fixed for this image size
                h = w = 128 // st
                if _in_bounds(gx, gy, h, w) and _representable(cx, cy, st, gx, gy):
                    candidates.append((s, gx, gy))
            # then adjacent cells of each scale, nearest first
            for s in scales:
                st = strides[s]
                h = w = 128 // st
                gx0, gy0 = _pixel_to_cell(cx, cy, st)
                neigh = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        gx, gy = gx0 + dx, gy0 + dy
                        if _in_bounds(gx, gy, h, w) and _representable(cx, cy, st, gx, gy):
                            d = abs((gx + 0.5) * st - cx) + abs((gy + 0.5) * st - cy)
                            neigh.append((d, s, gx, gy))
                neigh.sort()
                candidates.extend((s, gx, gy) for _, s, gx, gy in neigh)
            placed = False
            for s, gx, gy in candidates:
                key = (b, gy, gx)
                if key in matches[s]:
                    continue
                matches[s][key] = encode_target(box, classes[i], strides[s], gx, gy)
                placed = True
                break
            if not placed:
                unmatched += 1
                collisions += 1
    return matches, dict(unmatched=unmatched, collisions=collisions)


def yolo_loss(outputs, labels):
    """Loss dict for two scale outputs.  Empty images still supervise objectness."""
    matches, stats = match_targets(labels)
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 2:
        raise ValueError('expected the two stride outputs')
    device = outputs[0].device
    zero = outputs[0].new_tensor(0.0)
    obj_total = zero
    box_total = zero
    cls_total = zero
    positive = 0
    for s, (out, cells) in enumerate(zip(outputs, matches)):
        stride = STRIDES[s]
        obj = out[..., 4]
        neg = F.softplus(obj) * obj.sigmoid().square()
        objloss = neg.sum()
        reg = zero
        cls = zero
        if cells:
            keys = list(cells)
            b = torch.tensor([k[0] for k in keys], device=device, dtype=torch.long)
            y = torch.tensor([k[1] for k in keys], device=device, dtype=torch.long)
            x = torch.tensor([k[2] for k in keys], device=device, dtype=torch.long)
            pred = out[b, y, x]
            objloss = objloss - neg[b, y, x].sum() + F.softplus(-pred[:, 4]).sum()
            grid = torch.stack([x, y], dim=1).to(dtype=pred.dtype)
            xyxy = decode_boxes(pred, stride, grid)
            gt_boxes = torch.tensor([v['box'] for v in cells.values()],
                                    device=device, dtype=pred.dtype)
            gt_cls = torch.tensor([v['cls'] for v in cells.values()], device=device, dtype=torch.long)
            reg = (3.0 * (1.0 - box_iou(xyxy, gt_boxes))).sum()
            reg = reg + 0.4 * F.smooth_l1_loss(xyxy / stride, gt_boxes / stride, reduction='sum') / 4.0
            cls = F.cross_entropy(pred[:, 5:], gt_cls, reduction='sum')
            positive += len(cells)
        obj_total = obj_total + objloss
        box_total = box_total + reg
        cls_total = cls_total + cls
    denom = float(max(1, positive))
    total = (obj_total + box_total + cls_total) / denom
    return dict(total=total, obj=obj_total / denom, box=box_total / denom, cls=cls_total / denom,
                positive=positive, **stats)
