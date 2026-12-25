"""Replay archived pixels to check hazard detection and old blocked headings."""
from pathlib import Path
import json

import numpy as np

from wood_exploration import Exploration, lava_pixels


def audit():
    source = Path(__file__).resolve().parent / 'diagnostics'
    result = {}
    for path in sorted((source/'wood_eval_seeds_10').glob('*/frames.npz')):
        with np.load(path) as data:
            counts = [lava_pixels(frame) for frame in data['frames']]
            first = next((int(t) for t, n in zip(data['ticks'], counts) if n >= 10), None)
            result[path.parent.name] = {'first': first, 'max_pixels': max(counts)}
    print('Baseline hazard candidates:', result)
    assert result['307']['first'] == 1258
    assert len(result) == 10 and sum(v['first'] is not None for v in result.values()) == 1

    case = source/'wood_safe_explore_1/23'
    rows = [json.loads(line) for line in (case/'trace.jsonl').read_text().splitlines()]
    with np.load(case/'frames.npz') as data:
        frames = data['frames']
        assert [row['tick'] for row in rows] == list(data['ticks'][:-1])
    alternatives = []
    for i, row in enumerate(rows):
        if row.get('explore') != 'scan' or (i and rows[i-1].get('explore') == 'scan'):
            continue
        # Score each sweep independently. Do not simulate the resulting movement.
        route = Exploration()
        probe = {}
        for j in range(i, i+12):
            route.search(frames[j], rows[j]['state'], rows[j]['tick'], 0, probe)
        old = rows[i+11]['explore_heading']
        new = probe['explore_heading']
        print('Recorded sweep:', row['tick'], 'old:', old, 'rescored:', new)
        if old == 320:
            alternatives.append(new)
    assert alternatives and all(new != 320 for new in alternatives)


if __name__ == '__main__':
    audit()
