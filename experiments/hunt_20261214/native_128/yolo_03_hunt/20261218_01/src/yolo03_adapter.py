"""Independent YOLO 03 inference adapter.  Does not modify active_hunt.Vision.

The crop verifier, class order, objectness candidate mode, integration score and
controller rules are inherited unchanged; only the detector state and the
optional candidate-score water correction are added here.
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
H = RUN.parents[2]
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))
sys.path.insert(0, str(N / 'hunt_crop_01'))
sys.path.insert(0, str(HERE))

from active_hunt import Vision  # noqa: E402
from yolo02_model import TinyYolo02Aux, candidate_batch, CLASSES, NUM_CLASSES  # noqa: E402
from water_filter import apply_filter  # noqa: E402
from train import crop, Verifier  # noqa: E402


class Yolo03Vision(Vision):
    """Same interface as active_hunt.Vision, with selectable detector and water filter."""

    def __init__(self, weights, use_water=False, penalty=0.0, device='cpu'):
        super().__init__()
        self.weights = str(weights)
        net = TinyYolo02Aux()
        ckpt = torch.load(self.weights, map_location=device)
        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        net.load_state_dict(state)
        self.model = net.to(device).eval().requires_grad_(False)
        self.use_water = bool(use_water)
        self.penalty = float(penalty)

    @torch.inference_mode()
    def __call__(self, im):
        det = candidate_batch(self.model, torch.from_numpy(im[None]), mode='objectness',
                              min_score=.19)[0].tolist()
        if not det:
            return []
        patches = np.stack([crop(im, d[:4]) for d in det])
        ver = self.verifier(torch.from_numpy(patches)).softmax(1).tolist()
        result = []
        for d, p in zip(det, ver):
            x, y, u, v, obj, prod = d[:6]
            w, h = u - x, v - y
            if min(w, h) < 4:
                continue
            cx = (x + u) / 2
            cy = (y + v) / 2
            cls = d[6:12]
            k = int(np.argmax(cls[:4]))
            aux = prod / obj
            mass = sum(cls[:4])
            score = .38 * obj + .32 * aux + .2 * mass + .10 * sum(p[:4])
            result.append(dict(box=d[:4], cx=cx, cy=cy, w=w, h=h, kind=CLASSES[k],
                               obj=obj, aux=aux, mass=mass, wolf=cls[4], crop_wolf=p[4],
                               crop_prey=sum(p[:4]), score=score))
        if self.use_water:
            result = apply_filter(result, im, self.penalty)
        return result
