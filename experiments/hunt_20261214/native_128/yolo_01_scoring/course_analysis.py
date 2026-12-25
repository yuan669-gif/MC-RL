"""Derived diagnostics for schemes 1/2/3 on the course trajectories."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import CLASSES, NATIVE  # noqa: E402

FRAMES = HERE / 'course_scoring_frames.csv'
OLD_ATTEMPTS = NATIVE / 'decision_review' / 'attempts.csv'
ROUND5_LABELS = HERE / 'round5_attempt_labels.json'


def read_frames():
    rows = list(csv.DictReader(FRAMES.open()))
    for r in rows:
        r['tick'] = int(r['tick'])
        r['seed'] = int(r['seed'])
        for k in ('s1_present', 's2_present', 's3_active', 's3_fresh'):
            r[k] = r[k] == 'True' or r[k] == 'true'
        for k in ('s1_score', 's2_score', 's2_obj', 's3_score', 's2_nonprey_sum',
                  'old_score', 'old_life'):
            try:
                r[k] = float(r[k])
            except (KeyError, ValueError, TypeError):
                r[k] = None
        for k in ('s2_top_dist_center', 's2_nearest_dist_center', 's3_dist_center'):
            try:
                r[k] = float(r[k])
            except (KeyError, ValueError, TypeError):
                r[k] = None
        for k in ('s2_top_contains_center', 's2_nearest_contains_center',
                  's3_contains_center', 's2_conflict', 'old_seen'):
            r[k] = r[k] == 'True' or r[k] == 'true'
        for k in ('s1_probs', 's2_probs', 's3_probs'):
            try:
                r[k] = json.loads(r[k]) if r[k] else None
            except Exception:
                r[k] = None
    return rows


def gaps(flags, ticks):
    out = []
    start = None
    for flag, tick in zip(flags, ticks):
        if not flag:
            if start is None:
                start = [tick, tick, 1]
            else:
                start[1] = tick
                start[2] += 1
        elif start is not None:
            out.append(start)
            start = None
    if start is not None:
        out.append(start)
    return out


def window(rows, run, seed, lo, hi, scheme):
    sub = [r for r in rows if r['run'] == run and r['seed'] == seed and lo <= r['tick'] <= hi]
    ticks = [r['tick'] for r in sub]
    field = {'s1': 's1_present', 's2': 's2_present',
             's3_active': 's3_active', 's3_fresh': 's3_fresh',
             'old': 'old_seen'}[scheme]
    flags = [bool(r[field]) for r in sub]
    gg = gaps(flags, ticks)
    return dict(scheme=scheme, first=lo, last=hi, decisions=len(sub),
                present=sum(flags), missing=len(sub) - sum(flags),
                present_while_old_seen=sum(f and r['old_seen'] for f, r in zip(flags, sub)),
                old_seen_missing=sum(r['old_seen'] and not f for f, r in zip(flags, sub)),
                gaps=gg, longest_gap=max(gg, key=lambda x: x[2]) if gg else None)


def truth_labels():
    labels = {}
    for r in csv.DictReader(OLD_ATTEMPTS.open()):
        if r['run'] == '4':
            labels[('04', int(r['seed']), int(r['tick']))] = r['review']
    for r in json.loads(ROUND5_LABELS.read_text()):
        labels[('05', int(r['seed']), int(r['tick']))] = r['review']
    return labels


def main():
    rows = read_frames()
    summary = []
    # scheme-level continuity in the two successful seed-11 pursuits
    windows = [
        ('04', 11, 132, 364, 'round 4 pig pursuit before meat'),
        ('05', 11, 748, 972, 'round 5 final chase before meat'),
        ('05', 11, 132, 972, 'round 5 whole context'),
    ]
    for run, seed, lo, hi, note in windows:
        sub = {'run': run, 'seed': seed, 'first_tick': lo, 'last_tick': hi, 'note': note}
        for scheme in ('old', 's1', 's2', 's3_active', 's3_fresh'):
            sub[scheme] = window(rows, run, seed, lo, hi, scheme)
        summary.append(sub)
    (HERE / 'seed11_continuity.json').write_text(json.dumps(summary, indent=2))

    # All attack frames with their reviewed truth and three schemes.
    labels = truth_labels()
    attempts = []
    for r in rows:
        if r['action'] != 'attempt':
            continue
        truth = labels.get((r['run'], r['seed'], r['tick']), '?')
        attempts.append(dict(
            run=r['run'], seed=r['seed'], tick=r['tick'], truth=truth,
            old_pred=r['old_pred'], old_score=r['old_score'],
            s1_kind=r['s1_kind'], s1_score=r['s1_score'], s1_present=r['s1_present'],
            s2_kind=r['s2_kind'], s2_all_kind=r['s2_all_kind'], s2_score=r['s2_score'],
            s2_present=r['s2_present'], s2_nonprey_sum=r['s2_nonprey_sum'],
            s2_nearest_kind=r['s2_nearest_kind'], s2_nearest_score=r['s2_nearest_score'],
            s2_nearest_dist_center=r['s2_nearest_dist_center'],
            s2_nearest_contains_center=r['s2_nearest_contains_center'],
            s3_active=r['s3_active'], s3_fresh=r['s3_fresh'], s3_reason=r['s3_reason'],
            s3_kind=r['s3_kind'], s3_score=r['s3_score'],
            s3_dist_center=r['s3_dist_center'], s3_contains_center=r['s3_contains_center'],
        ))
    with (HERE / 'course_attempts_scoring.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(attempts[0]))
        w.writeheader()
        w.writerows(attempts)

    # 83 wolf segment details
    wolf = [r for r in rows if r['run'] == '05' and r['seed'] == 83 and 460 <= r['tick'] <= 616]
    wolf_rows = []
    for r in wolf:
        wolf_rows.append(dict(
            tick=r['tick'], action=r['action'], old_pred=r['old_pred'], old_score=r['old_score'],
            s1_kind=r['s1_kind'], s1_score=r['s1_score'], s1_present=r['s1_present'],
            s2_kind=r['s2_kind'], s2_all_kind=r['s2_all_kind'], s2_score=r['s2_score'],
            s2_present=r['s2_present'], s2_nonprey_sum=r['s2_nonprey_sum'],
            s3_active=r['s3_active'], s3_fresh=r['s3_fresh'], s3_reason=r['s3_reason'],
            s3_kind=r['s3_kind'], s3_score=r['s3_score'],
        ))
    with (HERE / 'wolf83_scoring.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(wolf_rows[0]))
        w.writeheader()
        w.writerows(wolf_rows)
    wolf_probs = np.array([r['s2_probs'] for r in wolf if r['s2_probs'] is not None])
    wolf_summary = dict(
        decisions=len(wolf),
        s1_present=sum(r['s1_present'] for r in wolf),
        s2_present=sum(r['s2_present'] for r in wolf),
        s3_active=sum(r['s3_active'] for r in wolf),
        s3_fresh=sum(r['s3_fresh'] for r in wolf),
        s2_top_median_probs={k: float(np.median(wolf_probs[:, i])) for i, k in enumerate(CLASSES)} if len(wolf_probs) else {},
        s2_top_argmax_counts=dict(Counter(r['s2_all_kind'] for r in wolf)),
        s1_top_argmax_counts=dict(Counter(r['s1_kind'] for r in wolf)),
        key_tick=[
            {k: r[k] for k in ('tick', 'action', 'old_pred', 'old_score', 's1_kind', 's1_score',
                               's1_present', 's2_kind', 's2_all_kind', 's2_score', 's2_present',
                               's2_nonprey_sum', 's3_active', 's3_fresh', 's3_reason', 's3_kind', 's3_score')}
            for r in wolf if r['tick'] in (480, 492, 504, 508, 512, 520, 568, 588, 600, 612)
        ],
    )
    # 607 black sheep segment
    sheep = [r for r in rows if r['run'] == '05' and r['seed'] == 607 and 580 <= r['tick'] <= 620]
    sheep_rows = []
    for r in sheep:
        sheep_rows.append(dict(
            tick=r['tick'], action=r['action'], old_pred=r['old_pred'], old_score=r['old_score'],
            s1_kind=r['s1_kind'], s1_score=r['s1_score'], s1_present=r['s1_present'],
            s2_kind=r['s2_kind'], s2_all_kind=r['s2_all_kind'], s2_score=r['s2_score'],
            s2_present=r['s2_present'], s2_nonprey_sum=r['s2_nonprey_sum'],
            s3_active=r['s3_active'], s3_fresh=r['s3_fresh'], s3_reason=r['s3_reason'],
            s3_kind=r['s3_kind'], s3_score=r['s3_score'],
        ))
    with (HERE / 'sheep607_scoring.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sheep_rows[0]))
        w.writeheader()
        w.writerows(sheep_rows)
    # Attack-frame gate summary by run and reviewed truth.
    att_summary = []
    for run in ('04', '05'):
        for truth in sorted({r['truth'] for r in attempts if r['run'] == run}):
            part = [r for r in attempts if r['run'] == run and r['truth'] == truth]
            att_summary.append(dict(
                run=run, truth=truth, n=len(part),
                s1_present=sum(r['s1_present'] for r in part),
                s2_present=sum(r['s2_present'] for r in part),
                s3_active=sum(r['s3_active'] for r in part),
                s3_fresh=sum(r['s3_fresh'] for r in part),
            ))
    with (HERE / 'course_attempt_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(att_summary[0]))
        w.writeheader()
        w.writerows(att_summary)
    # 211 attack-frame positions and scores
    pig211 = [r for r in attempts if r['seed'] == 211 and r['run'] == '05']
    with (HERE / 'pig211_attack_scoring.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pig211[0]))
        w.writeheader()
        w.writerows(pig211)
    # 47/401 background diagnostics and scheme-3 false tracks
    bg = []
    for run in ('04', '05'):
        for seed in (47, 401):
            sub = [r for r in rows if r['run'] == run and r['seed'] == seed]
            bg.append(dict(
                run=run, seed=seed, decisions=len(sub),
                s1_present=sum(r['s1_present'] for r in sub),
                s2_present=sum(r['s2_present'] for r in sub),
                s3_active=sum(r['s3_active'] for r in sub),
                s3_fresh=sum(r['s3_fresh'] for r in sub),
                old_attempt_ticks=[r['tick'] for r in sub if r['action'] == 'attempt'],
                s3_active_old_attempt_ticks=[r['tick'] for r in sub if r['action'] == 'attempt' and r['s3_active']],
            ))
    # Class probability summaries for the known course diagnostic segments.
    def probs_for(sub):
        ps = [r['s2_probs'] for r in sub if r['s2_probs'] is not None]
        if not ps:
            return {}
        a = np.array(ps)
        return {k: dict(median=float(np.median(a[:, i])), mean=float(np.mean(a[:, i])))
                for i, k in enumerate(CLASSES)}
    close = [r for r in rows if (r['run'], r['seed']) in (('05', 11),) and
             r['tick'] in (864, 868, 936, 940, 944, 960, 968, 972)]
    class_summary = dict(
        wolf_segment=probs_for(wolf),
        black_sheep_segment=probs_for(sheep),
        pig_close_segment=probs_for(close),
    )
    out = dict(
        wolf83=wolf_summary, background=bg, pig211_attack=pig211,
        class_probabilities=class_summary,
        note='course truth for 83/607/211/11 is from visual review and task handoff; no independent box labels',
    )
    (HERE / 'course_diagnostics.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(dict(wolf=wolf_summary, background=bg), indent=2))


if __name__ == '__main__':
    main()
