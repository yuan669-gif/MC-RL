"""Class-probability summary for scheme 3's active/tracked candidates."""
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import CLASSES, CUT, center, overlaps  # noqa: E402
from tracker_eval import clip_groups, is_conflict, run_sequence  # noqa: E402


def summarize(name, records, selection):
    clips = clip_groups(records)
    states = {}
    for key, seq in clips.items():
        for r, st in zip(seq, run_sequence(seq, selection['retain_threshold'],
                                           selection['grace_ticks'])):
            states[(r['seed'], r['index'])] = st
    group_probs = defaultdict(list)
    group_scores = defaultdict(list)
    for r in records:
        key = (r['seed'], r['index'])
        p = None
        score = None
        if key in states:
            st = states[key]
            if st['localized']:
                p = st['probs']
                score = st['score']
        elif r['mask'] is not None:
            c = r['cands2'][0] if r['cands2'] else None
            if (c is not None and c['score'] >= CUT and not is_conflict(c)
                    and overlaps(r['mask'], *center(c['box']))):
                p = c['probs']
                score = c['score']
        else:
            c = r['cands2'][0] if r['cands2'] else None
            if c is not None and c['score'] >= CUT and not is_conflict(c):
                p = c['probs']
                score = c['score']
        if p is None:
            continue
        if r['species'] == 'cow':
            g = 'cow'
        elif r['species'] == 'pig':
            g = 'pig'
        elif r['species'] == 'sheep':
            g = 'red_sheep' if r['group'] == 'red_phase' else 'normal_sheep'
        elif r['group'] in ('wall', 'open'):
            g = 'empty'
        else:
            g = 'hard'
        group_probs[g].append(p)
        group_scores[g].append(score)
    rows = []
    for g in ('cow', 'pig', 'normal_sheep', 'red_sheep', 'empty', 'hard'):
        if not group_probs[g]:
            continue
        a = np.array(group_probs[g])
        row = dict(split=name, group=g, n=len(a), median_score=float(np.median(group_scores[g])))
        for i, k in enumerate(CLASSES):
            row['median_' + k] = float(np.median(a[:, i]))
            row['mean_' + k] = float(np.mean(a[:, i]))
        rows.append(row)
    return rows


def main():
    sel = json.loads((HERE / 'tracker_selection.json').read_text())
    out = []
    for name in ('cal', 'test'):
        recs = pickle.load((HERE / f'{name}_records.pkl').open('rb'))
        out += summarize(name, recs, sel)
    with (HERE / 'scheme3_class_probabilities.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print('wrote', len(out))


if __name__ == '__main__':
    main()
