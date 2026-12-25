"""Reproduce the frozen YOLO 02 controller-level water false positives.

This is an offline diagnostic on the four course-failure frames; no course
frame enters any training/calibration/test selection pool.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
H = RUN.parents[2]              # experiments/hunt_20261214
N = H / 'native_128'
sys.path.insert(0, str(H))
sys.path.insert(0, str(N / 'yolo_02_prep'))
sys.path.insert(0, str(N / 'hunt_crop_01'))
sys.path.insert(0, str(HERE))

from active_hunt import Vision  # noqa: E402
from water_filter import water_risk  # noqa: E402


def trace_target(seed, tick):
    rows = [json.loads(l) for l in (N / 'course_hunt_tight' / str(seed) / 'trace.jsonl').open() if l.strip()]
    for row in rows:
        if int(row['tick']) == int(tick):
            return row
    raise KeyError((seed, tick))


def frame_at(seed, tick):
    z = np.load(N / 'course_hunt_tight' / str(seed) / 'frames.npz')
    idx = np.where(z['ticks'] == int(tick))[0]
    if len(idx) != 1:
        raise KeyError((seed, tick, idx))
    i = int(idx[0])
    return z['frames'][i].copy(), i


def main():
    out = RUN / 'baseline'
    out.mkdir(exist_ok=True)
    vision = Vision()
    report = []
    for seed, tick in ((307, 432), (607, 916)):
        row = trace_target(seed, tick)
        trace = row.get('target')
        if trace is None:
            raise RuntimeError(f'no target at {seed}/{tick}')
        image, frame_index = frame_at(seed, tick)
        candidates = vision(image)
        # Match the logged target candidate by box IoU and reproduce its score.
        tb = np.asarray(trace['box'], dtype=float)
        best = None
        for d in candidates:
            b = np.asarray(d['box'], dtype=float)
            ix1, iy1 = max(tb[0], b[0]), max(tb[1], b[1])
            ix2, iy2 = min(tb[2], b[2]), min(tb[3], b[3])
            inter = max(0., ix2 - ix1) * max(0., iy2 - iy1)
            area = max(0., tb[2] - tb[0]) * max(0., tb[3] - tb[1]) + max(0., b[2] - b[0]) * max(0., b[3] - b[1]) - inter
            iou = inter / max(area, 1e-9)
            if best is None or iou > best[0]:
                best = (iou, d)
        risk, feats = water_risk(image, tb)
        if best is None:
            raise RuntimeError(f'no candidate for {seed}/{tick}')
        iou, d = best
        old_target = float(trace['obj']) * float(trace['aux'])
        item = dict(seed=seed, tick=tick, frame_index=frame_index,
                    trace_target=trace, matched_iou=iou, matched_candidate=d,
                    recomputed_score=float(d['score']),
                    trace_score=float(trace['score']),
                    trace_old_target_score=old_target,
                    trace_old_cut=.76,
                    trace_old_would_release=bool(old_target >= .76),
                    trace_controller_thresholds=dict(new=.55, linked=.47),
                    trace_controller_score=float(trace['score']),
                    trace_controller_would_release=bool(float(trace['score']) >= .47),
                    water_risk=risk, water_features=feats,
                    score_after={str(p): float(float(trace['score']) - p * risk) for p in (.1, .2, .3)},
                    trace_action=row.get('action'), trace_ready=row.get('ready'),
                    trace_centered=row.get('centered'), trace_near=row.get('near'),
                    trace_box_area=row.get('target', {}).get('box_area'),
                    trace_min_area=row.get('target', {}).get('min_area'))
        report.append(item)
        im = Image.fromarray(image.copy())
        dr = ImageDraw.Draw(im)
        x1, y1, x2, y2 = tb
        dr.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=1)
        im.save(out / f'course_{seed}_t{tick}.png')
    (out / 'course_water_lookup.json').write_text(json.dumps(report, indent=2))
    print(json.dumps([{k: v for k, v in r.items() if k not in ('trace_target', 'matched_candidate')}
                      for r in report], indent=2))


if __name__ == '__main__':
    main()
