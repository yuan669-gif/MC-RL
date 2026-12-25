"""Replay schemes 1/2/3 on the fourth/fifth-round course trajectories.

Scheme-3 parameters come from the CAL selection; course frames are diagnostic
only and are not used to choose any threshold or tracking parameter.
"""
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import (  # noqa: E402
    CLASSES, CUT, NATIVE, center, infer_cells, load_net, select_candidates,
)
from tracker_eval import is_conflict, run_sequence  # noqa: E402

RUNS = ('04', '05')
SEEDS = (11, 23, 47, 83, 149, 211, 307, 401, 503, 607)
OUT = HERE
# Fields in the trace kept for correlation with the old controller.
TRACE_FIELDS = ('action', 'seen', 'predicted', 'raw_score', 'ready', 'confirmed',
                'life', 'flash_gain', 'native_xy', 'target', 'verifier')


def main():
    t0 = time.time()
    net, saved = load_net()
    selection = json.loads((OUT / 'tracker_selection.json').read_text())
    rows_out = []
    summary = []
    for run in RUNS:
        root = NATIVE / f'course_hunt_{run}'
        for seed in SEEDS:
            path = root / str(seed)
            trace = [json.loads(line) for line in (path / 'trace.jsonl').read_text().splitlines()]
            with np.load(path / 'frames.npz') as z:
                frames = z['frames']
                ticks = [int(t) for t in z['ticks']]
            assert len(trace) == len(frames) == len(ticks)
            assert [r['tick'] for r in trace] == ticks
            recs = []
            for start in range(0, len(frames), 16):
                cells = infer_cells(net, torch.from_numpy(frames[start:start + 16]))
                for j, (b, o, p) in enumerate(cells):
                    i = start + j
                    c1_all = select_candidates(b, o, p, 'max')
                    c1 = [c for c in c1_all if c['all_kind'] < 3]
                    c2 = select_candidates(b, o, p, 'prey')
                    recs.append(dict(run=run, seed=seed, index=i, tick=ticks[i],
                                     row=trace[i], cands1=c1, cands2=c2, mask=None))
            states = run_sequence(recs, selection['retain_threshold'], selection['grace_ticks'])
            for r, st in zip(recs, states):
                row = r['row']
                c1 = r['cands1'][0] if r['cands1'] else None
                c2 = r['cands2'][0] if r['cands2'] else None
                prey_cut2 = [c for c in r['cands2'] if c['score'] >= CUT]
                nearest = None
                if prey_cut2:
                    nearest = min(prey_cut2, key=lambda c: np.hypot(center(c['box'])[0] - 64,
                                                                     center(c['box'])[1] - 64))
                ncenter = center(nearest['box']) if nearest else None
                s2c = center(c2['box']) if c2 else None
                s3c = center(st['box']) if st.get('box') else None
                entry = dict(
                    run=run, seed=seed, tick=r['tick'],
                    action=row.get('action'), old_pred=row.get('predicted'),
                    old_score=row.get('raw_score'), old_seen=row.get('seen'),
                    old_ready=row.get('ready'), old_confirmed=row.get('confirmed'),
                    old_life=row.get('life'), old_flash_gain=row.get('flash_gain'),
                    old_native_xy=json.dumps(row.get('native_xy')),
                    old_target=json.dumps(row.get('target')),
                    s1_kind=CLASSES[c1['all_kind']] if c1 else '',
                    s1_score=float(c1['score']) if c1 else 0.,
                    s1_present=bool(c1 and c1['score'] >= CUT),
                    s1_probs=json.dumps(c1['probs']) if c1 else '',
                    s2_kind=CLASSES[c2['prey_kind']] if c2 else '',
                    s2_all_kind=CLASSES[c2['all_kind']] if c2 else '',
                    s2_score=float(c2['score']) if c2 else 0.,
                    s2_obj=float(c2['obj']) if c2 else 0.,
                    s2_present=bool(c2 and c2['score'] >= CUT),
                    s2_probs=json.dumps(c2['probs']) if c2 else '',
                    s2_nonprey_sum=float(c2['nonprey_sum']) if c2 else 0.,
                    s2_conflict=bool(c2 and is_conflict(c2)),
                    s2_top_dist_center=float(np.hypot(s2c[0] - 64, s2c[1] - 64)) if s2c else None,
                    s2_top_contains_center=bool(c2 and c2['box'][0] <= 64 <= c2['box'][2]
                                                and c2['box'][1] <= 64 <= c2['box'][3]),
                    s2_nearest_kind=CLASSES[nearest['prey_kind']] if nearest else '',
                    s2_nearest_score=float(nearest['score']) if nearest else 0.,
                    s2_nearest_dist_center=(float(np.hypot(ncenter[0] - 64, ncenter[1] - 64))
                                            if ncenter else None),
                    s2_nearest_contains_center=bool(nearest and nearest['box'][0] <= 64 <= nearest['box'][2]
                                                    and nearest['box'][1] <= 64 <= nearest['box'][3]),
                    s3_active=bool(st['active']), s3_fresh=bool(st['fresh']),
                    s3_reason=st.get('reason', ''),
                    s3_kind=CLASSES[st['kind']] if st.get('kind') is not None else '',
                    s3_all_kind=CLASSES[st['all_kind']] if st.get('all_kind') is not None else '',
                    s3_score=float(st.get('score', 0.)),
                    s3_probs=json.dumps(st.get('probs')) if st.get('probs') is not None else '',
                    s3_nonprey_sum=float(st.get('nonprey_sum', 0.)),
                    s3_center=json.dumps(list(s3c)) if s3c else '',
                    s3_dist_center=float(np.hypot(s3c[0] - 64, s3c[1] - 64)) if s3c else None,
                    s3_contains_center=bool(st.get('box') and st['box'][0] <= 64 <= st['box'][2]
                                            and st['box'][1] <= 64 <= st['box'][3]),
                )
                rows_out.append(entry)
            summary.append(dict(
                run=run, seed=seed, decisions=len(recs),
                attempts=sum(r['row'].get('action') == 'attempt' for r in recs),
                old_seen=sum(bool(r['row'].get('seen')) for r in recs),
                s1_present=sum(x['s1_present'] for x in rows_out[-len(recs):]),
                s2_present=sum(x['s2_present'] for x in rows_out[-len(recs):]),
                s3_active=sum(x['s3_active'] for x in rows_out[-len(recs):]),
                s3_fresh=sum(x['s3_fresh'] for x in rows_out[-len(recs):]),
            ))
            print('DONE', run, seed, flush=True)
    fields = list(rows_out[0].keys())
    with (OUT / 'course_scoring_frames.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)
    with (OUT / 'course_scoring_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (OUT / 'course_scoring.json').write_text(json.dumps(dict(
        selection=selection, cut=CUT, runs=RUNS, seeds=SEEDS,
        checkpoint_epoch=int(saved['epoch']), checkpoint_cut=float(saved['cut']),
        decisions=len(rows_out), timing_seconds=round(time.time() - t0, 1),
    ), indent=2))
    print('COMPLETE', len(rows_out), 'seconds', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
