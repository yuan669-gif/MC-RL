"""Inspect CAL sheep clips and scheme-2 detections (exploratory)."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import (  # noqa: E402
    CUT, PREY, CAL, center, infer_cells, load_net, overlaps, seed_frames,
    select_candidates, box,
)


def main():
    net, _ = load_net()
    s = seed_frames(CAL[0])
    records = []
    for i in range(0, len(s['images']), 16):
        cells = infer_cells(net, torch.from_numpy(s['images'][i:i + 16]))
        for j, (b, o, p) in enumerate(cells):
            idx = i + j
            cands = select_candidates(b, o, p, 'prey')
            c1 = select_candidates(b, o, p, 'max')
            prey1 = [c for c in c1 if c['all_kind'] in PREY]
            records.append(dict(
                idx=idx, pose=s['poses'][idx], tick=s['ticks'][idx], group=s['groups'][idx],
                species=s['species'][idx], mask=s['masks'][idx], cands=cands, cands1=prey1,
            ))
    clips = defaultdict(list)
    for r in records:
        if r['pose'] >= 66:
            clips[r['pose']].append(r)
    for pose, clip in sorted(clips.items()):
        clip.sort(key=lambda r: r['tick'])
        print('=== pose', pose, 'n', len(clip), 'ticks', [r['tick'] for r in clip], 'groups', [r['group'] for r in clip])
        for r in clip:
            top = r['cands'][0] if r['cands'] else None
            top1 = r['cands1'][0] if r['cands1'] else None
            def desc(c, mask):
                if c is None:
                    return 'none'
                x, y = center(c['box'])
                loc = mask is not None and overlaps(mask, x, y)
                return (f"{c['score']:.2f} {('cow','pig','sheep')[c['prey_kind']]} "
                        f"obj{c['obj']:.2f} p{np.round(c['probs'],2).tolist()} loc{int(loc)} "
                        f"bx{np.round(c['box'],0).tolist()}")
            print(r['tick'], r['group'], 's2', desc(top, r['mask']), 's1', desc(top1, r['mask']))
    print('=== background top score distribution and nonprey probabilities')
    bg = [r for r in records if r['mask'] is None]
    for scheme in ('cands1', 'cands'):
        vals = []
        nonprey = []
        for r in bg:
            if not r[scheme]:
                continue
            c = r[scheme][0]
            vals.append(c['score'])
            nonprey.append((c['max_nonprey'], c['nonprey_sum'], c['score']))
        vals = np.array(vals)
        print(scheme, 'n', len(vals), 'scores', np.round(np.percentile(vals, [50, 75, 90, 95, 99, 100]), 3).tolist())
        arr = np.array(nonprey)
        for th in (.2, .3, .4, .5):
            print('  above', th, int((vals >= th).sum()),
                  'nonprey max above', int(((vals >= th) & (arr[:, 0] >= th)).sum())
                  if len(arr) == len(vals) and len(vals) else '')
    # save for later probes
    import pickle
    with (HERE / 'cal_probe.pkl').open('wb') as f:
        pickle.dump(records, f)


if __name__ == '__main__':
    main()
