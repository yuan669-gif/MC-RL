"""Approximate the composite branch of SceneSampler for red-phase sheep.

This is a training-like synthetic probe, not an independent validation: one
red-phase sheep sprite is pasted on a training background using the same
resize/flip/contrast ranges.  It asks whether the frozen class head can name
the already-seen red sheep when it appears in the synthetic context.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import (  # noqa: E402
    CLASSES, CUT, FIT, box, center, infer_cells, load_net, overlaps, select_candidates,
    seed_frames,
)
from yolo_data import PUBLIC  # noqa: E402

OUT = HERE


def main():
    rng = np.random.default_rng(3127)
    # red sprites and local backgrounds
    sprites = []
    local_bg = []
    for seed in FIT:
        s = seed_frames(seed)
        for i in range(len(s['species'])):
            if s['species'][i] == 'sheep' and s['groups'][i] == 'red_phase':
                mask = s['masks'][i]
                x, y, u, v = box(mask)
                if min(u - x, v - y) >= 4 and mask.sum() >= .18 * (u - x) * (v - y):
                    sprites.append((s['images'][i][y:v, x:u].copy(), mask[y:v, x:u].copy()))
            elif s['species'][i] == 'empty':
                local_bg.append(s['images'][i])
    with np.load(PUBLIC) as z:
        backgrounds = local_bg + list(z['background'])
    count = 512
    images = []
    masks = []
    labels = []
    for _ in range(count):
        im = backgrounds[int(rng.integers(len(backgrounds)))].copy()
        rgb, mask = sprites[int(rng.integers(len(sprites)))]
        size = float(np.exp(rng.uniform(np.log(7), np.log(62))))
        factor = float(np.clip(size / max(mask.shape), .12, 3.))
        w, h = [max(4, round(z * factor)) for z in mask.shape[::-1]]
        x = int(rng.integers(1, 128 - w))
        y = int(rng.integers(max(1, 26 - h // 2), min(128 - h, 105 - h // 2)))
        patch = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_NEAREST)
        m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if m.sum() < 8:
            continue
        if rng.random() < .32:
            wool = (np.ptp(patch, axis=2) < 22) & (patch.min(2) > 90)
            patch = patch.copy()
            patch[wool] = (patch[wool] * rng.uniform(.08, .35)).astype(np.uint8)
        im[y:y + h, x:x + w][m] = patch[m]
        if rng.random() < .5:
            im = im[:, ::-1]
            x = 128 - x - w
        im = cv2.convertScaleAbs(im, alpha=rng.uniform(.72, 1.18), beta=rng.uniform(-4, 5))
        full = np.zeros((128, 128), bool)
        full[y:y + h, x:x + w] = m
        images.append(im)
        masks.append(full)
        labels.append((x, y, x + w, y + h))
    net, _ = load_net()
    rows = []
    for start in range(0, len(images), 16):
        cells = infer_cells(net, torch.from_numpy(np.stack(images[start:start + 16])))
        for j, (b, o, p) in enumerate(cells):
            i = start + j
            mask = masks[i]
            c1_all = select_candidates(b, o, p, 'max')
            c1 = [c for c in c1_all if c['all_kind'] < 3]
            c2 = select_candidates(b, o, p, 'prey')
            top1 = c1[0] if c1 else None
            top2 = c2[0] if c2 else None
            def loc(c):
                if c is None:
                    return False
                return overlaps(mask, *center(c['box']))
            rows.append(dict(s1_present=bool(top1 and top1['score'] >= CUT and loc(top1)),
                             s1_strict=bool(top1 and top1['score'] >= CUT and loc(top1)
                                            and top1['all_kind'] == 2),
                             s2_present=bool(top2 and top2['score'] >= CUT and loc(top2)),
                             s2_strict=bool(top2 and top2['score'] >= CUT and loc(top2)
                                            and top2['prey_kind'] == 2),
                             kind1=CLASSES[top1['all_kind']] if top1 else '',
                             kind2=CLASSES[top2['prey_kind']] if top2 else '',
                             probs=top2['probs'] if top2 else None,
                             score1=top1['score'] if top1 else 0.,
                             score2=top2['score'] if top2 else 0.))
    result = dict(
        note='training-like single-red-sheep composite probe, not held-out and not identical to multi-object SceneSampler batches',
        generated=len(rows), sprites=len(sprites), backgrounds=len(backgrounds),
        s1_present=sum(r['s1_present'] for r in rows), s1_strict=sum(r['s1_strict'] for r in rows),
        s2_present=sum(r['s2_present'] for r in rows), s2_strict=sum(r['s2_strict'] for r in rows),
        s1_kind=dict(Counter(r['kind1'] for r in rows)), s2_kind=dict(Counter(r['kind2'] for r in rows)),
    )
    p = np.array([r['probs'] for r in rows if r['probs'] is not None])
    if len(p):
        result['median_probs'] = {k: float(np.median(p[:, i])) for i, k in enumerate(CLASSES)}
    (OUT / 'fit_redphase_composite_probe.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
