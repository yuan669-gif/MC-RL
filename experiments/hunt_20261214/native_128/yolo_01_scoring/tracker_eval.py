"""Scheme 3: scheme-2 prey score plus target association, short loss retention,
and a non-prey conflict check.  Parameters are selected on CAL only.

CAL background frames are independent poses (collect_native teleports them),
so there is no natural background time stream.  Scheme-3 background numbers
here are per-frame false acquisitions after the conflict check; persistence of
a false target on an artificial stream is not counted.  Course trajectories
are used later as diagnostics only.
"""
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import CLASSES, overlaps, center  # noqa: E402

HARD_BANDS = ('drop', 'level', 'flower', 'birch', 'stone', 'hill')
CUT = .40
# Candidate short-term range, fixed a priori.  Association thresholds are also
# fixed a priori: CAL target clips have one sheep each and cannot identify
# multi-target switching parameters; they are not tuned on TEST/course.
GRACE_TICKS = (0, 3, 6, 9, 12)
RETAIN_THRESHOLDS = (.20, .25, .30, .35, .40)
CONFLICT_MASS = .50
ASSOC_IOU = .10
ASSOC_CENTER_PX = 8.0


def box_iou(a, b):
    w = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.


def is_conflict(c):
    return c['all_kind'] in (3, 4) or c['nonprey_sum'] >= CONFLICT_MASS


def track_localized(c, mask):
    if c is None or mask is None:
        return False
    return overlaps(mask, *center(c['box']))


class Tracker:
    def __init__(self):
        self.track = None
        self.last_detection_tick = None
        self.missed = 0

    def reset(self):
        self.track = None
        self.last_detection_tick = None
        self.missed = 0

    def step(self, record, tick):
        cands = record['cands2']
        matched = None
        if self.track is not None:
            best = None
            best_key = None
            for c in cands:
                if c['score'] < RETAIN_THRESHOLDS_MIN_CURRENT or is_conflict(c):
                    continue
                ov = box_iou(self.track['box'], c['box'])
                if ov >= ASSOC_IOU:
                    key = (2, ov, c['score'])
                else:
                    (cx, cy), (tx, ty) = center(c['box']), center(self.track['box'])
                    dist = float(np.hypot(cx - tx, cy - ty))
                    if dist > ASSOC_CENTER_PX:
                        continue
                    key = (1, -dist, c['score'])
                if best_key is None or key > best_key:
                    best_key, best = key, c
            if best is not None:
                matched = best
                self.track = best
                self.last_detection_tick = tick
                self.missed = 0
        if matched is not None:
            return dict(active=True, fresh=True, localized=track_localized(matched, record['mask']),
                        box=matched['box'], kind=matched['prey_kind'], score=matched['score'],
                        reason='associated', probs=matched['probs'], all_kind=matched['all_kind'],
                        nonprey_sum=matched['nonprey_sum'])
        if self.track is not None:
            if tick - self.last_detection_tick <= self.last_grace:
                self.missed += 1
                return dict(active=True, fresh=False,
                            localized=track_localized(self.track, record['mask']),
                            box=self.track['box'], kind=self.track['prey_kind'],
                            score=self.track['score'], reason='retained',
                            probs=self.track['probs'], all_kind=self.track['all_kind'],
                            nonprey_sum=self.track['nonprey_sum'])
            self.track = None
            self.last_detection_tick = None
            self.missed = 0
        # acquire a new target: top scheme-2 candidate passing the conflict check
        eligible = [c for c in cands if c['score'] >= CUT and not is_conflict(c)]
        if eligible:
            c = eligible[0]
            self.track = c
            self.last_detection_tick = tick
            self.missed = 0
            return dict(active=True, fresh=True, localized=track_localized(c, record['mask']),
                        box=c['box'], kind=c['prey_kind'], score=c['score'], reason='acquired',
                        probs=c['probs'], all_kind=c['all_kind'], nonprey_sum=c['nonprey_sum'])
        return dict(active=False, fresh=False, localized=False, box=None, kind=None,
                    score=0., reason='none', probs=None, all_kind=None, nonprey_sum=0.)


# max retention threshold is selected by momentarily replacing this constant
# through the `run_tracker` helper below; keeping it module-level makes the
# track function explicit without hidden global tuning.
RETAIN_THRESHOLDS_MIN_CURRENT = 0.20


def run_sequence(records, retain, grace, reset=True):
    tr = Tracker()
    tr.last_grace = grace
    global RETAIN_THRESHOLDS_MIN_CURRENT
    RETAIN_THRESHOLDS_MIN_CURRENT = retain
    out = []
    for r in records:
        out.append(tr.step(r, r['tick']))
    return out


def clip_groups(records):
    clips = defaultdict(list)
    for r in records:
        if r['species'] == 'sheep' and r['pose'] >= 66 and r['group'] in ('near', 'red_phase', 'moving'):
            clips[(r['seed'], r['pose'])].append(r)
    for k in clips:
        clips[k].sort(key=lambda r: r['tick'])
    return clips


def strata(r):
    if r['species'] == 'cow':
        return 'cow'
    if r['species'] == 'pig':
        return 'pig'
    if r['species'] == 'sheep':
        return 'red_sheep' if r['group'] == 'red_phase' else 'normal_sheep'
    return None


def single_frame_presence(r):
    eligible = [c for c in r['cands2'] if c['score'] >= CUT and not is_conflict(c)]
    if not eligible or r['mask'] is None:
        return False
    return track_localized(eligible[0], r['mask'])


def evaluate_cal(records, retain, grace):
    clips = clip_groups(records)
    tracker_results = {}
    for key, seq in clips.items():
        tracker_results.update({(r['seed'], r['index']): res for r, res in
                                zip(seq, run_sequence(seq, retain, grace))})
    out = []
    for r in records:
        key = (r['seed'], r['index'])
        if key in tracker_results:
            res = tracker_results[key]
            out.append(dict(record=r, **(res if res else {}), in_clip=True,
                            presence=res['localized']))
        elif r['mask'] is not None:
            p = single_frame_presence(r)
            out.append(dict(record=r, active=p, fresh=p, localized=p, in_clip=False,
                            presence=p, reason='single_frame'))
        else:
            # background: single-frame acquisition after conflict check
            eligible = [c for c in r['cands2'] if c['score'] >= CUT and not is_conflict(c)]
            out.append(dict(record=r, active=bool(eligible), fresh=bool(eligible),
                            localized=False, in_clip=False, presence=False,
                            reason='background', fp=bool(eligible)))
    return out


def cal_utility(out):
    by = defaultdict(lambda: [0, 0])
    empty = [0, 0]
    hard = [0, 0]
    for item in out:
        r = item['record']
        if r['species'] in ('cow', 'pig', 'sheep'):
            s = strata(r)
            by[s][1] += 1
            by[s][0] += int(item['presence'])
        elif r['mask'] is None:
            key = 'empty' if r['group'] in ('wall', 'open') else 'hard'
            if key == 'empty':
                empty[1] += 1
                empty[0] += int(item.get('fp', False))
            else:
                hard[1] += 1
                hard[0] += int(item.get('fp', False))
    recall = {s: (by[s][0] / by[s][1] if by[s][1] else 0.) for s in ('cow', 'pig', 'normal_sheep', 'red_sheep')}
    ef = empty[0] / max(1, empty[1])
    hf = hard[0] / max(1, hard[1])
    utility = float(np.mean(list(recall.values())) - 1.5 * ef - hf)
    return utility, recall, ef, hf


def select_params(records):
    grid = []
    best = None
    for retain in RETAIN_THRESHOLDS:
        for grace in GRACE_TICKS:
            out = evaluate_cal(records, retain, grace)
            u, rec, ef, hf = cal_utility(out)
            row = dict(retain=retain, grace_ticks=grace, utility=u, empty_fp_rate=ef,
                       hard_fp_rate=hf, **rec)
            grid.append(row)
            # Prefer higher utility; ties: shorter grace, higher retention threshold.
            key = (round(u, 12), -grace, retain)
            if best is None or key > best[0]:
                best = (key, row)
    return grid, best[1]


def group_metrics(records, retain, grace, threshold=CUT):
    clips = clip_groups(records)
    tracker_results = {}
    for key, seq in clips.items():
        tracker_results.update({(r['seed'], r['index']): res for r, res in
                                zip(seq, run_sequence(seq, retain, grace))})
    recs = []
    for r in records:
        key = (r['seed'], r['index'])
        if key in tracker_results:
            res = tracker_results[key]
            presence = bool(res['localized'])
            fresh = bool(res['fresh'] and res['localized'])
        elif r['mask'] is not None:
            p = single_frame_presence(r)
            presence = fresh = p
        else:
            eligible = [c for c in r['cands2'] if c['score'] >= threshold and not is_conflict(c)]
            presence = fresh = False
            fp = bool(eligible)
            recs.append(dict(record=r, presence=False, fresh=False, fp=fp, kind=None))
            continue
        recs.append(dict(record=r, presence=presence, fresh=fresh, fp=False, kind=None))
    defs = [('cow', lambda r: r['species'] == 'cow'),
            ('pig', lambda r: r['species'] == 'pig'),
            ('normal_sheep', lambda r: r['species'] == 'sheep' and r['group'] != 'red_phase'),
            ('red_sheep', lambda r: r['group'] == 'red_phase'),
            ('near', lambda r: r['group'] == 'near'),
            ('far', lambda r: r['group'] == 'far'),
            ('moving', lambda r: r['group'] == 'moving'),
            ('empty', lambda r: r['group'] in ('wall', 'open')),
            ('hard', lambda r: r['group'] in HARD_BANDS)]
    rows = []
    for name, pred in defs:
        sub = [x for x in recs if pred(x['record'])]
        if not sub:
            continue
        n = len(sub)
        pres = sum(x['presence'] for x in sub)
        fresh = sum(x['fresh'] for x in sub)
        fp = sum(x['fp'] for x in sub)
        rows.append(dict(group=name, n=n, presence=pres, presence_rate=pres / n,
                         fresh=fresh, fresh_rate=fresh / n, fp=fp, fp_rate=fp / n))
    return rows


def main():
    cal = pickle.load((HERE / 'cal_records.pkl').open('rb'))
    grid, selected = select_params(cal)
    with (HERE / 'tracker_cal_grid.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    print('selected', selected, flush=True)
    selection = dict(
        base_scheme='scheme2 prey-sum score, threshold .40',
        retain_threshold=selected['retain'], grace_ticks=selected['grace_ticks'],
        conflict_mass=CONFLICT_MASS, conflict_rule='all_kind nonprey OR nonprey_sum >= conflict_mass',
        assoc_iou=ASSOC_IOU, assoc_center_px=ASSOC_CENTER_PX,
        selection='CAL only; maximize mean presence over cow/pig/normal-sheep/red-sheep, '
                  'minus 1.5*empty_fp_rate and hard_fp_rate; ties prefer shorter grace and higher retain threshold',
        note='CAL background frames are independent teleports; retention risk on background streams is not counted',
    )
    (HERE / 'tracker_selection.json').write_text(json.dumps(selection, indent=2))
    # TEST evaluation after selection.
    test = pickle.load((HERE / 'test_records.pkl').open('rb'))
    cal_rows = group_metrics(cal, selected['retain'], selected['grace_ticks'])
    test_rows = group_metrics(test, selected['retain'], selected['grace_ticks'])
    with (HERE / 'tracker_metrics.csv').open('w', newline='') as f:
        fields = ['split'] + list(cal_rows[0])
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for split, rows in (('cal', cal_rows), ('test', test_rows)):
            for row in rows:
                w.writerow(dict(split=split, **row))
    # target clip localisation details for selected params
    for name, records in (('cal', cal), ('test', test)):
        clips = clip_groups(records)
        details = []
        for key, seq in clips.items():
            res = run_sequence(seq, selected['retain'], selected['grace_ticks'])
            for r, x in zip(seq, res):
                details.append(dict(seed=r['seed'], pose=r['pose'], tick=r['tick'],
                                    group=r['group'], species=r['species'],
                                    active=x['active'], fresh=x['fresh'],
                                    localized=x['localized'], score=x['score'],
                                    kind=x['kind'], reason=x['reason']))
        with (HERE / f'tracker_{name}_clips.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(details[0]))
            w.writeheader()
            w.writerows(details)
    print('cal', cal_rows)
    print('test', test_rows)


if __name__ == '__main__':
    main()
