"""Stress test: scheme-3 retention on CAL background frames as streams.

The CAL backgrounds (80 empty, 176 edge fixtures) were collected at independent
teleport poses, not as videos.  Feeding them in collection order with 3-tick
spacing is a conservative persistence stress test, not a natural clip.
"""
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tracker_eval import run_sequence  # noqa: E402

HARD = ('drop', 'level', 'flower', 'birch', 'stone', 'hill')


def main():
    recs = pickle.load((HERE / 'cal_records.pkl').open('rb'))
    sel = json.loads((HERE / 'tracker_selection.json').read_text())
    out = {}
    for name, pred in (('empty', lambda r: r['group'] in ('wall', 'open')),
                       ('hard', lambda r: r['group'] in HARD)):
        seq = [dict(r) for r in recs if pred(r)]
        for i, r in enumerate(seq):
            r['tick'] = 3 * i
        states = run_sequence(seq, sel['retain_threshold'], sel['grace_ticks'])
        out[name] = dict(frames=len(seq), active_frames=sum(s['active'] for s in states),
                         fresh_frames=sum(s['fresh'] for s in states),
                         note='artificial 3-tick stream of independent teleport poses')
    (HERE / 'background_stress.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
