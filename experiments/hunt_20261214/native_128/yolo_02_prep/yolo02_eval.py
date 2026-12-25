"""CAL score extraction and safety-first threshold/epoch selection."""
import numpy as np
import torch

from yolo02_model import PREY, candidate_batch

THRESHOLDS = np.round(np.arange(.05, 1.001, .01), 2)


def object_target_scores(model, frames, batch=16):
    """For each object, max target score among target-NMS boxes centered in its GT box.
    For each background frame, max target score among all target-NMS boxes.
    """
    objects, backgrounds = [], []
    for start in range(0, len(frames), batch):
        chunk = frames[start:start + batch]
        images = np.stack([f['image'] for f in chunk])
        cands = candidate_batch(model, torch.from_numpy(images),
                                mode='target', min_score=.05)
        for f, c in zip(chunk, cands):
            c = c.cpu().numpy()
            if len(c):
                centers = (c[:, :2] + c[:, 2:4]) / 2
                scores = c[:, 5]  # target score column
            else:
                centers = np.zeros((0, 2))
                scores = np.zeros(0)
            meta = dict(map=str(f['map']), sequence=str(f['sequence']),
                        source=f['source'], group=f['group'])
            for box, k in f['objects']:
                x1, y1, x2, y2 = map(float, box)
                inside = ((centers[:, 0] >= x1) & (centers[:, 0] <= x2) &
                          (centers[:, 1] >= y1) & (centers[:, 1] <= y2))
                score = float(scores[inside].max()) if inside.any() else 0.0
                objects.append(dict(score=score, cls=int(k), **meta))
            if f['background']:
                backgrounds.append(dict(score=float(scores.max()) if len(scores) else 0.0, **meta))
    return objects, backgrounds


def select_threshold(objects, backgrounds, max_wolf_fp=0, max_bg_rate=.01):
    """Lexicographic safety envelope (CAL only):
      0 wolf false releases and <=1% background false-positive frames, then max prey recall.
    Threshold ties prefer the lowest threshold; if no threshold is feasible, minimize
    wolf false, then background false, then maximize prey recall.
    """
    prey = [o for o in objects if o['cls'] in PREY]
    wolf = [o for o in objects if o['cls'] == 4]
    other = [o for o in objects if o['cls'] == 5]
    bg_n = max(1, len(backgrounds))
    best = None
    fallback = None
    for tau in THRESHOLDS:
        owl = sum(o['score'] >= tau for o in wolf)
        obg = sum(b['score'] >= tau for b in backgrounds)
        oprey = sum(o['score'] >= tau for o in prey)
        ooth = sum(o['score'] >= tau for o in other)
        info = dict(threshold=float(tau), wolf_fp=int(owl), bg_fp=int(obg),
                    bg_rate=float(obg / bg_n), prey_tp=int(oprey),
                    prey_n=len(prey), prey_recall=float(oprey / max(1, len(prey))),
                    other_fp=int(ooth), other_n=len(other), wolf_n=len(wolf),
                    bg_n=len(backgrounds), feasible=bool(owl <= max_wolf_fp and obg / bg_n <= max_bg_rate))
        # hard constraints first, then maximum prey recall; ties -> safer bg, then lower threshold
        if info['feasible']:
            key = (-oprey, obg, owl, float(tau))
            if best is None or key < best[0]:
                best = (key, info)
        # fallback only used if no feasible threshold exists at all
        key2 = (owl, obg, -oprey, float(tau))
        if fallback is None or key2 < fallback[0]:
            fallback = (key2, info)
    return best[1] if best is not None else fallback[1]


def epoch_rank(info):
    """Rank an epoch after threshold safety constraints: recall first, then safety, then later epoch."""
    return (info['prey_recall'], -info['bg_fp'], -info['wolf_fp'], -info.get('epoch', 0))
