"""Derived course-replay tables: attack-frame gates and seed-11 continuity."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = HERE / 'course_frames_04_05.csv'
ATTEMPTS = HERE / 'course_attempts.csv'
WINDOWS = [
    ('04', '11', 132, 364),   # pig tracking resumes here; first shot 196; meat 365
    ('05', '11', 748, 972),   # last re-acquisition before the successful final chase
    ('05', '11', 132, 972),   # whole run, for context
]


def read_rows():
    rows = list(csv.DictReader(ROWS.open()))
    for r in rows:
        for k in ('tick', 'seed'):
            r[k] = int(r[k])
        r['yolo_any'] = int(r['yolo_n_prey_ge_cut']) > 0
        r['yolo_near'] = r['yolo_nearest_prey_contains_center'] == 'True'
    return rows


def gaps(flags, ticks):
    """Consecutive false runs as (start_tick, end_tick, n_decisions)."""
    out = []
    start = None
    for flag, tick in zip(flags, ticks):
        if not flag:
            if start is None:
                start = (tick, tick, 1)
            else:
                start = (start[0], tick, start[2] + 1)
        else:
            if start is not None:
                out.append(start)
                start = None
    if start is not None:
        out.append(start)
    return out


def longest(g):
    return max(g, key=lambda x: x[2]) if g else None


def main():
    rows = read_rows()
    attempts = list(csv.DictReader(ATTEMPTS.open()))

    # attack-frame gate summary by round and reviewed truth
    summary = []
    for run in ('04', '05'):
        for truth in sorted({r['truth'] for r in attempts if r['run'] == run}):
            part = [r for r in attempts if r['run'] == run and r['truth'] == truth]
            dists = [float(r['yolo_nearest_prey_dist_center']) for r in part
                     if r['yolo_nearest_prey_dist_center'] not in ('', 'None', 'null')]
            rec = dict(
                run=run, truth=truth, n=len(part),
                top_prey_ge_cut=sum(float(r['yolo_top_score']) >= .4 for r in part),
                any_prey_ge_cut=sum(int(r['yolo_n_prey_ge_cut']) > 0 for r in part),
                top_contains_center_ge_cut=sum(
                    float(r['yolo_top_score']) >= .4 and r['yolo_top_contains_center'] == 'True'
                    for r in part),
                nearest_contains_center=sum(r['yolo_nearest_prey_contains_center'] == 'True' for r in part),
                nearest_le_8=sum(d <= 8 for d in dists),
                nearest_le_12=sum(d <= 12 for d in dists),
                nearest_le_16=sum(d <= 16 for d in dists),
                nearest_distance_median=round(float(np.median(dists)), 1) if dists else '',
                top_species_correct_ge_cut=(
                    sum(float(r['yolo_top_score']) >= .4 and r['yolo_top_kind'] == truth for r in part)
                    if truth in ('cow', 'pig', 'sheep') else ''),
            )
            summary.append(rec)
    with (HERE / 'gate_summary.csv').open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    totals = []
    for run in ('04', '05', None):
        part = [r for r in attempts if run is None or r['run'] == run]
        for label, group in (
            ('background_or_unclear', [r for r in part if r['truth'] in ('background', 'unclear')]),
            ('wolf_or_other_nonprey', [r for r in part if r['truth'] in ('wolf', 'other')]),
            ('prey_animal', [r for r in part if r['truth'] in ('cow', 'pig', 'sheep')]),
        ):
            dists = [float(r['yolo_nearest_prey_dist_center']) for r in group
                     if r['yolo_nearest_prey_dist_center'] not in ('', 'None', 'null')]
            totals.append(dict(
                run=run or 'all', label=label, n=len(group),
                any_prey_ge_cut=sum(int(r['yolo_n_prey_ge_cut']) > 0 for r in group),
                nearest_contains_center=sum(r['yolo_nearest_prey_contains_center'] == 'True' for r in group),
                nearest_le_16=sum(d <= 16 for d in dists),
            ))
    with (HERE / 'gate_totals.csv').open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(totals[0]))
        w.writeheader()
        w.writerows(totals)

    # per-attempt gate flags, useful for filtering the original table
    enriched = []
    for r in attempts:
        dist = r['yolo_nearest_prey_dist_center']
        d = float(dist) if dist not in ('', 'None', 'null') else None
        enriched.append(dict(
            run=r['run'], seed=r['seed'], tick=r['tick'], truth=r['truth'],
            old_pred=r['old_pred'], old_score=r['old_score'],
            yolo_top_kind=r['yolo_top_kind'], yolo_top_score=r['yolo_top_score'],
            yolo_any=r['yolo_prey_ge_cut'],
            yolo_top_contains_center=r['yolo_top_contains_center'],
            yolo_nearest_kind=r['yolo_nearest_prey_kind'],
            yolo_nearest_score=r['yolo_nearest_prey_score'],
            yolo_nearest_dist_center=dist,
            yolo_nearest_contains_center=r['yolo_nearest_prey_contains_center'],
            yolo_near_8=bool(d is not None and d <= 8),
            yolo_near_12=bool(d is not None and d <= 12),
            yolo_near_16=bool(d is not None and d <= 16),
            yolo_species_correct=bool(r['truth'] in ('cow', 'pig', 'sheep')
                                      and r['yolo_top_kind'] == r['truth']
                                      and float(r['yolo_top_score']) >= .4),
        ))
    with (HERE / 'attempt_analysis.csv').open('w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(enriched[0]))
        w.writeheader()
        w.writerows(enriched)

    continuity = {}
    for run, seed, lo, hi in WINDOWS:
        part = [r for r in rows if r['run'] == run and r['seed'] == int(seed) and lo <= r['tick'] <= hi]
        ticks = [r['tick'] for r in part]
        old = [r['old_seen'] == 'True' for r in part]
        yolo = [r['yolo_any'] for r in part]
        near = [r['yolo_near'] for r in part]
        gaps_any = gaps(yolo, ticks)
        gaps_near = gaps(near, ticks)
        missing_old = [r['tick'] for r, o, y in zip(part, old, yolo) if o and not y]
        gaps_old = gaps([bool(o and y) for o, y in zip(old, yolo)], ticks)
        both_attacks = []
        for r in part:
            if r['action'] == 'attempt':
                both_attacks.append(dict(
                    tick=r['tick'], old_pred=r['old_pred'], old_score=float(r['old_score']),
                    yolo_top_kind=r['yolo_top_kind'], yolo_top_score=float(r['yolo_top_score']),
                    yolo_any=r['yolo_any'], yolo_nearest_contains_center=r['yolo_near'],
                    nearest_dist=r['yolo_nearest_prey_dist_center'],
                ))
        key = f'{run}_{seed}_{lo}_{hi}'
        continuity[key] = dict(
            run=run, seed=seed, first_tick=lo, last_tick=hi, decisions=len(part),
            old_seen=sum(old), yolo_any_ge_cut=sum(yolo), yolo_near_center=sum(near),
            yolo_missing_while_old_seen=missing_old, n_yolo_missing_while_old_seen=len(missing_old),
            gaps_yolo_any=[list(g) for g in gaps_any], longest_gap_yolo_any=longest(gaps_any),
            gaps_yolo_near_center=[list(g) for g in gaps_near],
            longest_gap_yolo_near_center=longest(gaps_near),
            old_seen_false_ticks=[t for t, o in zip(ticks, old) if not o],
            gaps_old_and_yolo_any=[list(g) for g in gaps_old],
            longest_gap_old_and_yolo_any=longest(gaps_old),
            top_kind_counts=dict(Counter(r['yolo_top_kind'] for r in part if r['yolo_top_kind'])),
            attacks=both_attacks,
        )
    (HERE / 'continuity_11.json').write_text(json.dumps(continuity, indent=2))
    print(json.dumps(summary, indent=2))
    print(json.dumps(continuity, indent=2))


if __name__ == '__main__':
    main()
