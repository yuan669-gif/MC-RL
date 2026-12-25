"""Exploratory CAL scoring probe (kept for provenance; formal outputs are in score_eval.py)."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import (  # noqa: E402
    CUT, PREY, CAL, infer_cells, load_net, overlaps, center, seed_frames,
    select_candidates, verify_scheme1,
)

import cv2  # noqa: E402
cv2.setNumThreads(1)


def evaluate(seed_data, thresh, scheme):
    rows = []
    for f in seed_data:
        cands = f['cands2'] if scheme == 'prey' else f['cands1']
        if scheme == 'max':
            eligible = [c for c in cands if c['all_kind'] in PREY]
        else:
            eligible = cands
        top = eligible[0] if eligible else None
        top_ok = False
        top_strict = False
        if top is not None:
            x, y = center(top['box'])
            loc = f['mask'] is not None and overlaps(f['mask'], x, y)
            top_ok = bool(loc and top['score'] >= thresh)
            kind = top['all_kind'] if scheme == 'max' else top['prey_kind']
            top_strict = bool(top_ok and f['species'] in ('cow', 'pig', 'sheep')
                              and kind == ('cow', 'pig', 'sheep').index(f['species']))
        any_ok = False
        if f['mask'] is not None:
            for c in eligible:
                x, y = center(c['box'])
                if c['score'] >= thresh and overlaps(f['mask'], x, y):
                    any_ok = True
                    break
        rows.append(dict(seed=f['seed'], group=f['group'], species=f['species'],
                         mask=f['mask'] is not None, top_ok=top_ok, top_strict=top_strict,
                         any_ok=any_ok,
                         top_score=top['score'] if top else 0.0,
                         top_obj=top['obj'] if top else 0.0,
                         top_probs=top['probs'] if top else None,
                         top_kind=(top['all_kind'] if scheme == 'max' else top['prey_kind']) if top else -1,
                         top=top))
    return rows


def main():
    net, saved = load_net()
    seed_data = []
    for seed in CAL:
        print('load', seed, flush=True)
        s = seed_frames(seed)
        batches = []
        for i in range(0, len(s['images']), 16):
            images = torch.from_numpy(s['images'][i:i + 16])
            cells = infer_cells(net, images)
            for j, (b, o, p) in enumerate(cells):
                idx = i + j
                if idx % 100 == 0:
                    pass
                c1 = select_candidates(b, o, p, 'max')
                c2 = select_candidates(b, o, p, 'prey')
                batches.append(dict(seed=seed, group=s['groups'][idx], species=s['species'][idx],
                                    mask=s['masks'][idx], tick=s['ticks'][idx], pose=s['poses'][idx],
                                    cands1=c1, cands2=c2))
        if seed == CAL[0]:
            verify_scheme1(net, torch.from_numpy(s['images'][:16]))
            print('scheme1 verification ok')
        seed_data.extend(batches)
    print('frames', len(seed_data))
    # quick CAL scores
    for scheme in ('max', 'prey'):
        rows = evaluate(seed_data, .4, scheme)
        print('===', scheme, 'at .40')
        for label, pred in [
            ('normal animal', lambda r: r['mask'] and r['group'] != 'red_phase'),
            ('red_phase', lambda r: r['group'] == 'red_phase'),
            ('near', lambda r: r['group'] == 'near'),
            ('far', lambda r: r['group'] == 'far'),
            ('moving', lambda r: r['group'] == 'moving'),
            ('empty', lambda r: r['group'] in ('wall', 'open')),
            ('hard', lambda r: r['group'] in ('drop', 'level', 'flower', 'birch', 'stone', 'hill')),
        ]:
            sub = [r for r in rows if pred(r)]
            print(label, len(sub), 'top_ok', sum(r['top_ok'] for r in sub),
                  'any_ok', sum(r['any_ok'] for r in sub), 'strict', sum(r['top_strict'] for r in sub),
                  'fp', sum(r['top_score'] >= .4 for r in sub) if not sub[0]['mask'] else '')
    # threshold sweeps, top_ok and any_ok
    for scheme in ('max', 'prey'):
        print('=== sweep', scheme)
        for th in [.2, .25, .3, .35, .4, .45, .5, .55, .6]:
            rows = evaluate(seed_data, th, scheme)
            def rate(label, pred, key):
                sub = [r for r in rows if pred(r)]
                return sum(r[key] for r in sub) / max(1, len(sub))
            print(th,
                  'normal top/any %.3f/%.3f' % (rate('normal', lambda r: r['mask'] and r['group'] != 'red_phase', 'top_ok'),
                                                rate('normal', lambda r: r['mask'] and r['group'] != 'red_phase', 'any_ok')),
                  'red top/any %.3f/%.3f' % (rate('red', lambda r: r['group'] == 'red_phase', 'top_ok'),
                                             rate('red', lambda r: r['group'] == 'red_phase', 'any_ok')),
                  'empty %.3f' % (sum(r['top_score'] >= th for r in rows if r['group'] in ('wall', 'open')) /
                                 max(1, sum(r['group'] in ('wall', 'open') for r in rows))),
                  'hard %.3f' % (sum(r['top_score'] >= th for r in rows if r['group'] in ('drop', 'level', 'flower', 'birch', 'stone', 'hill')) /
                                max(1, sum(r['group'] in ('drop', 'level', 'flower', 'birch', 'stone', 'hill') for r in rows))))
    # class probability distribution at top scheme1 prey candidate for animal groups
    for scheme in ('max', 'prey'):
        rows = evaluate(seed_data, 0., scheme)
        print('=== class probabilities', scheme)
        for label, pred in [('cow', lambda r: r['species'] == 'cow'), ('pig', lambda r: r['species'] == 'pig'),
                            ('sheep', lambda r: r['species'] == 'sheep' and r['group'] != 'red_phase'),
                            ('red', lambda r: r['group'] == 'red_phase')]:
            sub = [r for r in rows if pred(r) and r['top'] is not None]
            if not sub:
                continue
            ps = np.array([r['top_probs'] for r in sub])
            print(label, len(sub), 'mean', np.round(ps.mean(0), 3).tolist(),
                  'median', np.round(np.median(ps, 0), 3).tolist())


if __name__ == '__main__':
    main()
