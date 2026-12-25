"""Frozen YOLO 01 scoring experiments; no training and no game access.

The model still has five classes: cow, pig, sheep, wolf, other.  A chicken
class cannot be scored with these weights (chickens were not in the training
labels and there is no chicken head); see REPORT.md for the next-architecture
requirement.
"""
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HUNT = Path(__file__).resolve().parents[2]
NATIVE = HUNT / 'native_128'
REVIEW = NATIVE / 'yolo_01_review'
sys.path.insert(0, str(HUNT))

from tiny_yolo import CLASSES, TinyYolo, decode, detect, iou  # noqa: E402
from yolo_data import CAL, FIT, TEST, source  # noqa: E402

CHECKPOINT = NATIVE / 'yolo_01' / 'candidate.pt'
CUT = .40
PREY = (0, 1, 2)
NONPREY = (3, 4)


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
def infer_cells(net, images):
    """Return raw cell boxes/objectness/all class probabilities per image."""
    raw_outputs = net(images)
    per_scale = []
    for k, raw in enumerate(raw_outputs):
        n, h, w, _ = raw.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=raw.device), torch.arange(w, device=raw.device), indexing='ij'
        )
        boxes = decode(raw, k, torch.stack([x, y], -1)).clamp(0, 128)
        obj = raw[..., 4].sigmoid()
        probs = raw[..., 5:].softmax(-1)
        per_scale.append((boxes.reshape(n, -1, 4), obj.reshape(n, -1), probs.reshape(n, -1, 5)))
    out = []
    for i in range(raw_outputs[0].shape[0]):
        boxes = torch.cat([part[0][i] for part in per_scale]).cpu().numpy()
        obj = torch.cat([part[1][i] for part in per_scale]).cpu().numpy()
        probs = torch.cat([part[2][i] for part in per_scale]).cpu().numpy()
        out.append((boxes, obj, probs))
    return out


def score_vector(obj, probs, scheme):
    if scheme == 'max':
        return obj * probs[:, :].max(axis=1)
    if scheme == 'prey':
        return obj * probs[:, list(PREY)].sum(axis=1)
    raise ValueError(scheme)


def select_candidates(boxes, obj, probs, scheme, minimum=.05, nms_iou=.45,
                      max_pre=64, max_out=16):
    """Reproduce the original selection/NMS pipeline for a chosen score."""
    scores = score_vector(obj, probs, scheme)
    valid = (scores >= minimum) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    idx = np.flatnonzero(valid)
    idx = idx[np.argsort(-scores[idx], kind='stable')[:max_pre]]
    keep = []
    while len(idx) and len(keep) < max_out:
        j = idx[0]
        keep.append(int(j))
        if len(idx) == 1:
            break
        rest = idx[1:]
        ov = iou(torch.from_numpy(boxes[j]), torch.from_numpy(boxes[rest])).numpy()
        idx = rest[ov < nms_iou]
    out = []
    for j in keep:
        p = probs[j]
        prey_sum = float(p[list(PREY)].sum())
        out.append(dict(
            box=[float(v) for v in boxes[j]],
            score=float(scores[j]),
            obj=float(obj[j]),
            probs=[float(v) for v in p],
            all_kind=int(np.argmax(p)),
            prey_kind=int(np.argmax(p[list(PREY)])),
            prey_probs=[float(p[k] / prey_sum) for k in PREY] if prey_sum > 0 else [0., 0., 0.],
            prey_sum=prey_sum,
            nonprey_sum=float(p[list(NONPREY)].sum()),
            max_nonprey=float(p[list(NONPREY)].max()),
        ))
    return out


def center(b):
    return int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)


def overlaps(mask, x, y):
    return x >= 0 and bool(mask[max(0, y - 4):y + 6, max(0, x - 4):x + 6].any())


def box(mask):
    y, x = np.where(mask)
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def iou_np(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def seed_frames(seed):
    """Load one existing seed's frames in the order used by yolo_data.local."""
    with np.load(source(seed), allow_pickle=True) as z:
        if seed >= 9200:
            n = len(z['pov'])
            return dict(
                images=z['pov'], masks=[None] * n, species=['hard'] * n,
                groups=[str(v) for v in z['band']], ticks=[-1] * n, poses=[-1] * n,
                seed=seed, hard=True,
            )
        n = len(z['pov'])
        return dict(
            images=z['pov'], masks=[m if m.any() else None for m in z['mask']],
            species=[str(v) for v in z['species']],
            groups=[str(v) for v in z['group']], ticks=[int(v) for v in z['tick']],
            poses=[int(v) for v in z['pose']], seed=seed, hard=False,
        )


def frame_sets(seeds):
    for seed in seeds:
        yield seed_frames(seed)


def verify_scheme1(net, images):
    """Check that our scoring/max pipeline reproduces original tiny_yolo.detect."""
    raw = infer_cells(net, images)
    ours = [select_candidates(*item, 'max') for item in raw]
    reference = detect(net, images)
    for i, (mine, ref) in enumerate(zip(ours, reference)):
        a = np.array([[c['box'][0], c['box'][1], c['box'][2], c['box'][3], c['score'], c['all_kind']]
                      for c in mine], dtype=np.float32).reshape(-1, 6)
        b = ref.numpy().reshape(-1, 6)
        assert a.shape == b.shape and np.allclose(a, b, atol=1e-5), (i, a, b)
    return True
