"""Lightweight YOLO-style detector with log-wh boxes and no fixed anchors."""
import torch
from torch import nn
from torch.nn import functional as F


def conv(c, d, k=3, s=1):
    return nn.Sequential(nn.Conv2d(c, d, k, s, k // 2, bias=False), nn.BatchNorm2d(d), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(conv(c, c // 2, 1), conv(c // 2, c))

    def forward(self, x):
        return x + self.layers(x)


def make_head(c, n_classes):
    layer = nn.Conv2d(c, 5 + n_classes, 1)
    with torch.no_grad():
        layer.bias.zero_()
        layer.bias[4] = -4.0
    return nn.Sequential(conv(c, c), layer)


class TinyWoodYolo(nn.Module):
    def __init__(self, n_classes=1):
        super().__init__()
        self.n_classes = int(n_classes)
        self.shallow = nn.Sequential(conv(3, 16, 3, 2), conv(16, 32, 3, 2), Residual(32))
        self.middle = nn.Sequential(conv(32, 48, 3, 2), Residual(48), Residual(48))
        self.deep = nn.Sequential(conv(48, 80, 3, 2), Residual(80), conv(80, 32, 1))
        self.merge8 = conv(80, 64)
        self.up = conv(64, 24, 1)
        self.merge4 = conv(56, 40)
        self.small = make_head(40, self.n_classes)
        self.large = make_head(64, self.n_classes)

    def forward(self, rgb):
        """rgb: float [B,3,H,W] in [0,1]. Returns stride-4, stride-8 outputs."""
        x = rgb.float() * 2.0 - 1.0
        a = self.shallow(x)                       # 32x32
        b = self.middle(a)                        # 16x16
        c = F.interpolate(self.deep(b), scale_factor=2, mode='nearest')  # 16x16
        mid = self.merge8(torch.cat([b, c], 1))   # 16x16
        hi = self.merge4(torch.cat([a, F.interpolate(self.up(mid), scale_factor=2, mode='nearest')], 1))
        return (self.small(hi).permute(0, 2, 3, 1), self.large(mid).permute(0, 2, 3, 1))


def decode_boxes(raw, stride, grid):
    """raw [...,5+C] logits; grid [...,2] integer cell (x,y). Pixel-space xyxy."""
    xy = (raw[..., :2].sigmoid() * 2.0 - 0.5 + grid) * stride
    wh = raw[..., 2:4].clamp(-5.0, 5.0).exp() * stride
    return torch.cat([xy - wh / 2.0, xy + wh / 2.0], dim=-1)


def box_iou(a, b):
    inter_wh = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0)
    inter = inter_wh.prod(dim=-1)
    area_a = (a[..., 2:] - a[..., :2]).prod(dim=-1)
    area_b = (b[..., 2:] - b[..., :2]).prod(dim=-1)
    return inter / (area_a + area_b - inter).clamp_min(1e-6)


def all_cell_grids(raws):
    grids = []
    for k, raw in enumerate(raws):
        n, h, w, _ = raw.shape
        y, x = torch.meshgrid(torch.arange(h, device=raw.device), torch.arange(w, device=raw.device),
                              indexing='ij')
        grids.append(torch.stack([x, y], dim=-1))
    return grids


@torch.inference_mode()
def detect(net, images, minimum=0.05, nms_iou=0.45, max_det=20):
    """images: float [B,3,H,W] in [0,1]. Returns a list of [n,6] boxes (xyxy,score,class)."""
    raws = net(images)
    grids = all_cell_grids(raws)
    parts = []
    for k, (raw, grid) in enumerate(zip(raws, grids)):
        stride = (4, 8)[k]
        boxes = decode_boxes(raw, stride, grid).clamp(0.0, float(images.shape[-1]))
        if net.n_classes == 1:
            score = raw[..., 4].sigmoid()
            kind = torch.zeros_like(score)
        else:
            cls_prob, kind = raw[..., 5:].softmax(-1).max(-1)
            score = raw[..., 4].sigmoid() * cls_prob
        parts.append(torch.cat([boxes, score[..., None], kind[..., None].float()], dim=-1).reshape(raw.shape[0], -1, 6))
    all_det = torch.cat(parts, dim=1)
    results = []
    for det in all_det:
        det = det[(det[:, 4] >= minimum) & (det[:, 2] > det[:, 0]) & (det[:, 3] > det[:, 1])]
        det = det[det[:, 4].argsort(descending=True)[:max_det * 3]]
        keep = []
        while det.numel() and len(keep) < max_det:
            best = det[0]
            keep.append(best)
            rest = det[1:]
            # class-aware NMS; the target model is single-class today.
            same = rest[:, 5] == best[5]
            suppress = torch.zeros(rest.shape[0], dtype=torch.bool, device=det.device)
            if rest.shape[0]:
                suppress[same] = box_iou(best[:4], rest[same, :4]) >= nms_iou
            det = rest[~suppress]
        results.append(torch.stack(keep) if keep else torch.empty((0, 6)))
    return results
