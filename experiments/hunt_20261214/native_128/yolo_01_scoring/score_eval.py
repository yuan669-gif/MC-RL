"""CAL-selected scoring comparison for schemes 1 and 2 (frozen yolo_01).

Only calibration (9020/9220) is used to choose thresholds.  TEST is reported
after the selection and is diagnostic only.
"""
import csv
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import (  # noqa: E402
    CAL, CHECKPOINT, CLASSES, CUT, FIT, PREY, TEST, box, center, infer_cells,
    load_net, overlaps, seed_frames, select_candidates, sha256, verify_scheme1,
)

OUT = HERE
HARD_BANDS = ('drop', 'level', 'flower', 'birch', 'stone', 'hill')
TARGET_STRATA = ('cow', 'pig', 'normal_sheep', 'red_sheep')


def build_records(net, seeds):
    records = []
    verify_once = True
    for seed in seeds:
        s = seed_frames(seed)
        for start in range(0, len(s['images']), 16):
            images = torch.from_numpy(s['images'][start:start + 16])
            if verify_once:
                verify_scheme1(net, images)
                verify_once = False
            cells = infer_cells(net, images)
            for j, (b, o, p) in enumerate(cells):
                i = start + j
                c1_all = select_candidates(b, o, p, 'max')
                c1 = [c for c in c1_all if c['all_kind'] in PREY]
                c2 = select_candidates(b, o, p, 'prey')
                records.append(dict(
                    seed=seed, index=i, species=s['species'][i], group=s['groups'][i],
                    tick=s['ticks'][i], pose=s['poses'][i], mask=s['masks'][i],
                    cands1=c1, cands2=c2, c1_all=c1_all,
                ))
    return records


def top_candidate(r, scheme):
    return (r['cands1'][0] if r['cands1'] else None) if scheme == 1 else \
           (r['cands2'][0] if r['cands2'] else None)


def candidate_species(c, scheme):
    return ('cow', 'pig', 'sheep')[c['all_kind']] if scheme == 1 else \
           ('cow', 'pig', 'sheep')[c['prey_kind']]


def localized(c, mask):
    if c is None or mask is None:
        return False
    return overlaps(mask, *center(c['box']))


def frame_flags(r, scheme, threshold):
    """Detection existence (any prey), strict species and background FP."""
    cands = r['cands1'] if scheme == 1 else r['cands2']
    top = top_candidate(r, scheme)
    target = r['mask'] is not None
    top_loc = localized(top, r['mask'])
    top_ok = bool(target and top is not None and top_loc and top['score'] >= threshold)
    strict = bool(top_ok and candidate_species(top, scheme) == r['species'])
    any_ok = False
    if target:
        for c in cands:
            if c['score'] >= threshold and localized(c, r['mask']):
                any_ok = True
                break
    fp = bool((not target) and top is not None and top['score'] >= threshold)
    return dict(top_ok=top_ok, strict=strict, any_ok=any_ok, fp=fp,
                top_loc=top_loc, top=top)


def strata(r):
    if r['species'] == 'cow':
        return 'cow'
    if r['species'] == 'pig':
        return 'pig'
    if r['species'] == 'sheep':
        return 'red_sheep' if r['group'] == 'red_phase' else 'normal_sheep'
    return None


def sweep(records, scheme):
    rows = []
    # score lists: top candidate exists for enough frames
    thresholds = [round(.05 + .01 * i, 2) for i in range(90)]
    for th in thresholds:
        cache = [frame_flags(r, scheme, th) for r in records]
        strata_counts = Counter()
        strata_hits = Counter()
        for r, f in zip(records, cache):
            s = strata(r) if r['mask'] is not None else None
            if s:
                strata_counts[s] += 1
                strata_hits[s] += int(f['top_ok'])
        empty = [r for r in records if r['group'] in ('wall', 'open')]
        hard = [r for r in records if r['group'] in HARD_BANDS]
        ef = sum(f['fp'] for r, f in zip(records, cache) if r['group'] in ('wall', 'open')) / max(1, len(empty))
        hf = sum(f['fp'] for r, f in zip(records, cache) if r['group'] in HARD_BANDS) / max(1, len(hard))
        rec = {s: (strata_hits[s] / strata_counts[s] if strata_counts[s] else 0.) for s in TARGET_STRATA}
        u2 = np.mean([rec[s] for s in TARGET_STRATA]) - 1.5 * ef - hf
        # original-style presence utility: species groups with all sheep pooled
        sheep_hits = strata_hits['normal_sheep'] + strata_hits['red_sheep']
        sheep_n = strata_counts['normal_sheep'] + strata_counts['red_sheep']
        u1 = (rec['cow'] + rec['pig'] + (sheep_hits / sheep_n if sheep_n else 0)) / 3 - 1.5 * ef - hf
        rows.append(dict(threshold=th, cow=rec['cow'], pig=rec['pig'],
                         normal_sheep=rec['normal_sheep'], red_sheep=rec['red_sheep'],
                         empty_fp=ef, hard_fp=hf, utility_presence=u2, utility_3group=u1))
    return rows


def select_threshold(rows):
    best = max(rows, key=lambda r: (r['utility_presence'], -r['threshold']))
    return best


def eval_groups(records, scheme, threshold):
    rows = []
    definitions = [
        ('cow', lambda r: r['species'] == 'cow'),
        ('pig', lambda r: r['species'] == 'pig'),
        ('normal_sheep', lambda r: r['species'] == 'sheep' and r['group'] != 'red_phase'),
        ('red_sheep', lambda r: r['group'] == 'red_phase'),
        ('near', lambda r: r['group'] == 'near'),
        ('far', lambda r: r['group'] == 'far'),
        ('moving', lambda r: r['group'] == 'moving'),
        ('empty', lambda r: r['group'] in ('wall', 'open')),
        ('hard', lambda r: r['group'] in HARD_BANDS),
    ]
    for name, pred in definitions:
        sub = [r for r in records if pred(r)]
        if not sub:
            continue
        flags = [frame_flags(r, scheme, threshold) for r in sub]
        rec = dict(group=name, n=len(sub), top_present=sum(f['top_ok'] for f in flags),
                   any_present=sum(f['any_ok'] for f in flags), strict=sum(f['strict'] for f in flags),
                   fp=sum(f['fp'] for f in flags))
        rec['top_present_rate'] = rec['top_present'] / rec['n']
        rec['any_present_rate'] = rec['any_present'] / rec['n']
        rec['strict_rate'] = rec['strict'] / rec['n']
        rec['fp_rate'] = rec['fp'] / rec['n']
        rows.append(rec)
    return rows


def class_prob_summary(records, scheme):
    out = []
    definitions = [('cow', lambda r: r['species'] == 'cow'),
                   ('pig', lambda r: r['species'] == 'pig'),
                   ('normal_sheep', lambda r: r['species'] == 'sheep' and r['group'] != 'red_phase'),
                   ('red_sheep', lambda r: r['group'] == 'red_phase'),
                   ('near', lambda r: r['group'] == 'near'),
                   ('empty', lambda r: r['group'] in ('wall', 'open')),
                   ('hard', lambda r: r['group'] in HARD_BANDS)]
    for name, pred in definitions:
        sub = []
        for r in records:
            if not pred(r):
                continue
            top = top_candidate(r, scheme)
            if top is not None:
                sub.append(top)
        if not sub:
            continue
        arr = np.array([c['probs'] for c in sub])
        scores = np.array([c['score'] for c in sub])
        objs = np.array([c['obj'] for c in sub])
        rec = dict(group=name, n=len(sub))
        for i, cls in enumerate(CLASSES):
            rec['median_' + cls] = float(np.median(arr[:, i]))
            rec['mean_' + cls] = float(np.mean(arr[:, i]))
        rec['median_obj'] = float(np.median(objs))
        rec['median_score'] = float(np.median(scores))
        rec['score_q10'] = float(np.quantile(scores, .1))
        rec['score_q90'] = float(np.quantile(scores, .9))
        rec['argmax_counts'] = json.dumps(dict(Counter(CLASSES[int(np.argmax(c['probs']))] for c in sub)))
        out.append(rec)
    return out


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    net, saved = load_net()
    assert float(saved['cut']) == CUT and int(saved['epoch']) == 17
    cal = build_records(net, CAL)
    print('CAL records', len(cal), flush=True)
    sweeps = {}
    selections = {}
    for scheme in (1, 2):
        rows = sweep(cal, scheme)
        sweeps[scheme] = rows
        selections[scheme] = select_threshold(rows)
        print('scheme', scheme, 'selected', selections[scheme], flush=True)
    write_csv(OUT / 'cal_sweep.csv', [
        dict(scheme=s, **row) for s, rows in sweeps.items() for row in rows
    ])
    # A smaller readable calibration table at .05 grid
    write_csv(OUT / 'cal_sweep_005.csv', [
        dict(scheme=s, **row) for s, rows in sweeps.items() for row in rows
        if abs(row['threshold'] * 100 - round(row['threshold'] * 100 / 5) * 5) < 1e-9
    ])
    # Save caches for tracker and later analysis.  Masks are kept as arrays.
    with (OUT / 'cal_records.pkl').open('wb') as f:
        pickle.dump(cal, f)

    # Diagnostic test only after the CAL selection is frozen.
    test = build_records(net, TEST)
    print('TEST records', len(test), flush=True)
    with (OUT / 'test_records.pkl').open('wb') as f:
        pickle.dump(test, f)

    # Verify that scheme 1 at the published .40 cut reproduces the previous
    # same-batch holdout table exactly (presence = any-prey-localized here).
    test_at_040 = eval_groups(test, 1, .40)
    check = {r['group']: r for r in test_at_040}
    assert check['cow']['strict'] == 34 and check['pig']['strict'] == 35, check
    assert check['normal_sheep']['strict'] + check['red_sheep']['strict'] == 206, check
    assert check['empty']['fp'] == 6 and check['hard']['fp'] == 3, check

    results = {}
    for scheme in (1, 2):
        th = selections[scheme]['threshold']
        results[scheme] = dict(
            selected=selections[scheme], threshold=th,
            cal=eval_groups(cal, scheme, th),
            test=eval_groups(test, scheme, th),
            cal_class=class_prob_summary(cal, scheme),
            test_class=class_prob_summary(test, scheme),
        )
    # Reference table at the same .40 threshold for both schemes.
    for scheme in (1, 2):
        results[scheme]['cal_at_040'] = eval_groups(cal, scheme, .40)
        results[scheme]['test_at_040'] = eval_groups(test, scheme, .40)
    # The corrected localization overlap for scheme 1 at .40 on TEST sheep.
    sheep = [r for r in test if r['species'] == 'sheep']
    loc_rows = []
    for r in sheep:
        f = frame_flags(r, 1, .40)
        loc_rows.append(dict(seed=r['seed'], index=r['index'], group=r['group'],
                             top_kind=candidate_species(f['top'], 1) if f['top'] else '',
                             top_score=float(f['top']['score']) if f['top'] else 0.,
                             top_localized=f['top_loc'], strict=f['strict'],
                             any_localized=f['any_ok'], fp=f['fp']))
    write_csv(OUT / 'localization_overlap_scheme1_040.csv', loc_rows)
    # 2x2 for sheep strict failures without species condition, plus separate strict species column.
    overlap = []
    for score_hi in (False, True):
        for loc in (False, True):
            sub = [r for r in loc_rows if (r['top_score'] >= .40) == score_hi and r['top_localized'] == loc]
            overlap.append(dict(top_score_ge_040=score_hi, top_localized=loc, n=len(sub),
                                strict_species=sum(r['strict'] for r in sub)))
    write_csv(OUT / 'localization_overlap_2x2.csv', overlap)
    # Save full table and a compact JSON.
    meta = dict(
        checkpoint=str(CHECKPOINT.relative_to(Path(__file__).resolve().parents[3])),
        sha256=sha256(CHECKPOINT), epoch=int(saved['epoch']), cut=float(saved['cut']),
        classes=list(CLASSES), target_classes=list(CLASSES[:3]),
        chicken='unavailable in frozen 5-class weights',
        selection_criterion=(
            'mean present recall over cow, pig, normal sheep, red-phase sheep '
            '- 1.5*empty_fp_rate - hard_fp_rate; top candidate, localized; CAL only'
        ),
        results=results, timing_seconds=round(time.time() - t0, 1),
    )
    # JSON cannot hold NaN; replace any non-finite values.
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
            return None
        return x
    (OUT / 'score_metrics.json').write_text(json.dumps(clean(meta), indent=2))
    with (OUT / 'score_results.pkl').open('wb') as f:
        pickle.dump(dict(meta=clean(meta), selections=selections, sweeps=sweeps,
                         cal=cal, test=test, results=results), f)
    print('COMPLETE', OUT, 'seconds', meta['timing_seconds'], flush=True)


if __name__ == '__main__':
    main()
