"""Shared frozen-weight helpers for the independent YOLO 01 offline review.

This module does not import the game or the old hunting controller.  It only
loads the frozen detector and replays it on RGB uint8 frames.
"""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HUNT = Path(__file__).resolve().parents[2]
NATIVE = HUNT / 'native_128'
sys.path.insert(0, str(HUNT))

from tiny_yolo import ANCHORS, CLASSES, STRIDES, TinyYolo, decode, detect, iou  # noqa: E402

CHECKPOINT = NATIVE / 'yolo_01' / 'candidate.pt'
CUT = 0.40


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_net():
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(1)
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    net = TinyYolo()
    net.load_state_dict(saved['state_dict'])
    net.eval()
    return net, saved


@torch.inference_mode()
def infer_details(net, images, minimum=.05):
    """Replay TinyYolo and return pre-NMS, post-NMS and maxima per image.

    ``pre`` is the top-64 candidate list used by tiny_yolo.detect before
    class-agnostic NMS.  Each entry is
    ``(x1,y1,x2,y2,score,kind,scale,status,by_index,by_kind)`` where status is
    0=kept, 1=suppressed by an earlier kept box, 2=not processed because the
    16-detection output cap was reached.  ``post`` is the exact detector
    output in kept order.
    """
    outputs = net(images)
    parts = []
    raw_scores = []
    for k, raw in enumerate(outputs):
        n, h, w, _ = raw.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=raw.device), torch.arange(w, device=raw.device), indexing='ij'
        )
        boxes = decode(raw, k, torch.stack([x, y], -1)).clamp(0, 128)
        cls, kind = raw[..., 5:].softmax(-1).max(-1)
        score = raw[..., 4].sigmoid() * cls
        parts.append(
            torch.cat([boxes, score[..., None], kind[..., None].float()], -1).reshape(n, -1, 6)
        )
        raw_scores.append((score.reshape(n, -1), kind.reshape(n, -1), k))
    everything = torch.cat(parts, 1)
    result = []
    for i in range(everything.shape[0]):
        full = everything[i]
        max_any = float(full[:, 4].max())
        prey_full = full[full[:, 5] < 3]
        max_prey = float(prey_full[:, 4].max()) if len(prey_full) else 0.0
        det = full[
            (full[:, 4] >= minimum)
            & (full[:, 2] > full[:, 0])
            & (full[:, 3] > full[:, 1])
        ]
        det = det[det[:, 4].argsort(descending=True)]
        truncated = len(det) > 64
        det = det[:64]
        n_pre = len(det)
        status = [-1] * n_pre
        suppressor = [-1] * n_pre
        work = list(range(n_pre))
        keep = []
        while work and len(keep) < 16:
            j = work[0]
            keep.append(j)
            status[j] = 0
            if len(work) == 1:
                work = []
                break
            rest = work[1:]
            overlap = iou(det[j, :4], det[rest, :4]) >= .45
            for r, flag in zip(rest, overlap.tolist()):
                if flag:
                    status[r] = 1
                    suppressor[r] = j
            work = [r for r, flag in zip(rest, overlap.tolist()) if not flag]
        for j in work:
            status[j] = 2
        pre = []
        for j in range(n_pre):
            box = det[j]
            by_idx = suppressor[j]
            pre.append(
                [
                    *[float(v) for v in box[:4]],
                    float(box[4]),
                    int(box[5]),
                    # infer scale from box size is not reliable; scale is not used below
                    -1,
                    status[j],
                    by_idx,
                    int(det[by_idx, 5]) if by_idx >= 0 else -1,
                ]
            )
        post = [pre[j][:6] for j in keep]
        result.append(
            dict(
                pre=pre,
                post=post,
                max_any=max_any,
                max_prey=max_prey,
                truncated=truncated,
                n_pre_ge_cut=sum(1 for p in pre if p[4] >= CUT),
            )
        )
    return result


def verify_detector(net, images):
    """Assert the detailed replay reproduces tiny_yolo.detect exactly."""
    ours = [item['post'] for item in infer_details(net, images)]
    ref = detect(net, images)
    for i, (a, b) in enumerate(zip(ours, ref)):
        aa = torch.tensor(a, dtype=torch.float32) if a else torch.empty((0, 6))
        if not aa.numel():
            assert len(b) == 0, (i, len(b))
        else:
            assert aa.shape == b.shape and torch.allclose(aa, b, atol=1e-6), (i, aa, b)
    return True


def overlaps(mask, x, y):
    """Same 10x10 reference footprint as compare_resolution.overlaps."""
    return x >= 0 and bool(mask[max(0, y - 4):y + 6, max(0, x - 4):x + 6].any())


def box(mask):
    y, x = np.where(mask)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def center(b):
    return int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)


def iou_np(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0
