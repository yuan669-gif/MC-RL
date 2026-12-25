"""Standalone CPU detector API.  Importing this module starts no game or download."""
import numpy as np
import torch

from .config import IMAGE_SIZE
from .model import TinyWoodYolo, detect as model_detect


class WoodDetector:
    def __init__(self, weights_path, device='cpu', threshold=None, nms_iou=0.45,
                 max_det=20, classes=None):
        self.device = torch.device(device)
        ckpt = torch.load(str(weights_path), map_location=self.device)
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state = ckpt['state_dict']
            meta = ckpt
        else:
            state = ckpt
            meta = {}
        self.classes = tuple(classes or meta.get('classes') or ('trunk',))
        self.net = TinyWoodYolo(n_classes=len(self.classes))
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()
        self.threshold = float(threshold if threshold is not None else meta.get('threshold', 0.35))
        self.nms_iou = float(nms_iou)
        self.max_det = int(max_det)

    @torch.no_grad()
    def detect(self, rgb):
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f'expected HWC RGB image, got {arr.shape}')
        if arr.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f'expected {IMAGE_SIZE}x{IMAGE_SIZE} RGB, got {arr.shape}')
        if arr.dtype != np.uint8:
            raise ValueError(f'expected uint8 RGB, got {arr.dtype}')
        x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(self.device)
        boxes = model_detect(self.net, x, minimum=self.threshold, nms_iou=self.nms_iou,
                             max_det=self.max_det)[0]
        out = []
        for row in boxes.cpu().tolist():
            x1, y1, x2, y2, score, kind = row
            out.append(dict(kind=self.classes[int(kind)], score=float(score),
                            xyxy=[float(x1), float(y1), float(x2), float(y2)]))
        out.sort(key=lambda d: d['score'], reverse=True)
        return out
