"""YOLO 02 six-class model, optional independent prey auxiliary head, losses."""
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
NUM_CLASSES = len(CLASSES)
PREY = (0, 1, 2, 3)
STRIDES = (4, 8)
ANCHORS = (10., 32.)


def conv(c, d, k=3, s=1):
    return nn.Sequential(nn.Conv2d(c, d, k, s, k // 2, bias=False), nn.BatchNorm2d(d), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(conv(c, c // 2, 1), conv(c // 2, c))

    def forward(self, x):
        return x + self.layers(x)


def head(c):
    layer = nn.Conv2d(c, 5 + NUM_CLASSES, 1)
    with torch.no_grad():
        layer.bias.zero_()
        layer.bias[4] = -4
    return nn.Sequential(conv(c, c), layer)


class TinyYolo02(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = nn.Sequential(conv(3, 16, 3, 2), conv(16, 32, 3, 2), Residual(32))
        self.middle = nn.Sequential(conv(32, 48, 3, 2), Residual(48), Residual(48))
        self.deep = nn.Sequential(conv(48, 80, 3, 2), Residual(80), conv(80, 32, 1))
        self.merge8 = conv(80, 64)
        self.up = conv(64, 24, 1)
        self.merge4 = conv(56, 40)
        self.small, self.large = head(40), head(64)

    def features(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1
        a = self.shallow(x)
        b = self.middle(a)
        c = F.interpolate(self.deep(b), scale_factor=2, mode='nearest')
        mid = self.merge8(torch.cat([b, c], 1))
        hi = self.merge4(torch.cat([a, F.interpolate(self.up(mid), scale_factor=2, mode='nearest')], 1))
        return hi, mid

    def forward(self, rgb):
        hi, mid = self.features(rgb)
        return (self.small(hi).permute(0, 2, 3, 1), self.large(mid).permute(0, 2, 3, 1))


class TinyYolo02Aux(TinyYolo02):
    """A shares every base weight; B adds only two 1x1 prey-logit heads."""
    def __init__(self):
        super().__init__()
        self.aux_small = nn.Conv2d(40, 1, 1)
        self.aux_large = nn.Conv2d(64, 1, 1)

    def forward(self, rgb):
        hi, mid = self.features(rgb)
        return (self.small(hi).permute(0, 2, 3, 1), self.large(mid).permute(0, 2, 3, 1),
                self.aux_small(hi).permute(0, 2, 3, 1), self.aux_large(mid).permute(0, 2, 3, 1))


def decode(raw, scale, grid):
    xy = (raw[..., :2].sigmoid() * 2 - .5 + grid) * STRIDES[scale]
    wh = (raw[..., 2:4].sigmoid() * 2).square() * ANCHORS[scale]
    return torch.cat([xy - wh / 2, xy + wh / 2], -1)


def iou(a, b):
    wh = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0)
    inter = wh.prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter
    return inter / union.clamp_min(1e-6)


def target_scores(raw, aux_raw=None):
    """Return objectness and target score per cell. raw is B,H,W,5+C."""
    obj = raw[..., 4].sigmoid()
    if aux_raw is not None:
        prey = aux_raw[..., 0].sigmoid()
    else:
        probs = raw[..., 5:5 + NUM_CLASSES].softmax(-1)
        prey = probs[..., :len(PREY)].sum(-1)
    return obj, obj * prey


def raw_candidates_scale(raw, scale, aux_raw=None, mode='target', min_score=.05,
                         topk=64, nms_iou=.45, max_det=16):
    """Decode one scale. mode='target' ranks by obj*prey; 'objectness' ranks by obj.
    Columns: box(4), ranked score, objectness, target score, class, class_probs(6).
    """
    n, h, w, _ = raw.shape
    device = raw.device
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device),
                          indexing='ij')
    boxes = decode(raw, scale, torch.stack([x, y], -1)).clamp(0, 128)
    obj, target = target_scores(raw, aux_raw)
    probs = raw[..., 5:5 + NUM_CLASSES].softmax(-1)
    flat_boxes = boxes.reshape(n, -1, 4)
    flat_obj = obj.reshape(n, -1)
    flat_target = target.reshape(n, -1)
    flat_probs = probs.reshape(n, -1, NUM_CLASSES)
    flat_score = flat_target if mode == 'target' else flat_obj
    flat_cls = flat_probs.argmax(-1)
    out = []
    for i in range(n):
        det = torch.cat([flat_boxes[i], flat_score[i, :, None], flat_obj[i, :, None],
                         flat_target[i, :, None], flat_cls[i, :, None].float(),
                         flat_probs[i]], -1)
        det = det[det[:, 4] >= min_score]
        det = det[det[:, 4].argsort(descending=True)[:topk]]
        keep = []
        while len(det) and len(keep) < max_det:
            b = det[0]
            keep.append(b)
            det = det[1:][iou(b[:4], det[1:, :4]) < nms_iou]
        out.append(torch.stack(keep) if keep else torch.empty((0, 8 + NUM_CLASSES)))
    return out


@torch.inference_mode()
def candidate_batch(model, images, mode='target', min_score=.05, topk=64,
                    nms_iou=.45, max_det=16):
    """Return per-image candidates with NMS across both scales."""
    outs = model(images)
    base = outs[:2]
    auxs = outs[2:] if len(outs) == 4 else (None, None)
    n = len(images)
    per_image = [[] for _ in range(n)]
    rows = []
    for s, (raw, aux) in enumerate(zip(base, auxs)):
        h, w = raw.shape[1:3]
        y, x = torch.meshgrid(torch.arange(h, device=raw.device), torch.arange(w, device=raw.device),
                              indexing='ij')
        boxes = decode(raw, s, torch.stack([x, y], -1)).clamp(0, 128)
        obj, target = target_scores(raw, aux)
        probs = raw[..., 5:5 + NUM_CLASSES].softmax(-1)
        flat = torch.cat([boxes.reshape(n, -1, 4),
                          obj.reshape(n, -1, 1),
                          target.reshape(n, -1, 1),
                          probs.reshape(n, -1, NUM_CLASSES)], -1)
        rows.append(flat)
    allrows = torch.cat(rows, 1)  # n, cells_total, 4+1+1+6=12
    out = []
    for i in range(n):
        det = allrows[i].clone()
        # columns: box(4), objectness, target, class probs(6)
        score = det[:, 5] if mode == 'target' else det[:, 4]
        # per-image selection must be done on CPU-friendly arrays; keep torch for NMS
        det = torch.cat([det, score[:, None]], 1)
        det = det[det[:, -1] >= min_score]
        det = det[det[:, -1].argsort(descending=True)[:topk]]
        keep = []
        while len(det) and len(keep) < max_det:
            b = det[0]
            keep.append(b)
            det = det[1:][iou(b[:4], det[1:, :4]) < nms_iou]
        if keep:
            # box(4), obj, target, probs(6), ranked score
            out.append(torch.stack(keep))
        else:
            out.append(torch.empty((0, 4 + 2 + NUM_CLASSES + 1)))
    return out


def losses(outputs, labels, aux_loss=False, lam=.5):
    """labels: list per image of (x1,y1,x2,y2,class). Returns obj,box,cls,aux components."""
    base = outputs[:2]
    auxs = outputs[2:] if aux_loss else None
    matches = [{}, {}]
    for b, items in enumerate(labels):
        for x, y, u, v, k in items:
            assert 0 <= x < u <= 128 and 0 <= y < v <= 128 and 0 <= k < NUM_CLASSES
            s = int(max(u - x, v - y) >= 20)
            key = b, (y + v) // (2 * STRIDES[s]), (x + u) // (2 * STRIDES[s])
            area = (u - x) * (v - y)
            if key not in matches[s] or matches[s][key][-1] < area:
                matches[s][key] = (x, y, u, v, k, area)
    terms = outputs[0].new_zeros(4)
    for s, (out, cells) in enumerate(zip(base, matches)):
        obj = out[..., 4]
        neg = F.softplus(obj) * obj.sigmoid().square()
        objloss, reg, cls = neg.sum(), out.new_zeros(()), out.new_zeros(())
        auxterm = out.new_zeros(())
        if cells:
            b, y, x = torch.tensor(list(cells), device=out.device).T
            gt = out.new_tensor(list(cells.values()))
            pred = out[b, y, x]
            objloss = objloss - neg[b, y, x].sum() + F.softplus(-pred[:, 4]).sum()
            xyxy = decode(pred, s, torch.stack((x, y), 1))
            reg = (3 * (1 - iou(xyxy, gt[:, :4]))).sum() + .4 * F.smooth_l1_loss(
                xyxy / STRIDES[s], gt[:, :4] / STRIDES[s], reduction='sum') / 4
            cls = F.cross_entropy(pred[:, 5:5 + NUM_CLASSES], gt[:, 4].long(), reduction='sum')
            if aux_loss:
                al = auxs[s][b, y, x, 0]
                prey_label = (gt[:, 4] < len(PREY)).float()
                auxterm = F.binary_cross_entropy_with_logits(al, prey_label, reduction='sum')
        terms = terms + torch.stack([objloss, reg, cls, auxterm])
    denominator = max(1, sum(map(len, matches)))
    return terms / denominator


def total_loss(terms, aux_loss=False, lam=.5):
    return terms[0] + terms[1] + terms[2] + (lam * terms[3] if aux_loss else 0)
