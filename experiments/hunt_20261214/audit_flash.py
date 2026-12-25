"""Offline color check on recorded frames. Does not alter the controller."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from wood_exploration import lava_pixels

OUT = HERE / 'native_128/course_hunt_01'


def color_counts(frame):
    if frame.shape == (128, 128, 3):
        # Match INTER_AREA 2x2 reduction on uint8.
        frame = ((frame.reshape(64, 2, 64, 2, 3).sum((1, 3)) + 2) // 4).astype(np.uint8)
    assert frame.shape == (64, 64, 3)
    r, g, b = frame[30:60, 16:48].astype(np.float32).transpose(2, 0, 1)
    mask = (r >= 170) & (g > 45) & (g < .63*r) & (b < .32*r)
    old = lava_pixels(frame)
    assert old == mask.sum()
    return old, int((mask & (g > b + 20)).sum())


def main():
    report = {'course': {}, 'controls': {}}
    for seed in json.loads((OUT / 'config.json').read_text())['new']:
        path = OUT / str(seed)
        rows = [json.loads(line) for line in (path / 'trace.jsonl').read_text().splitlines()]
        with np.load(path / 'frames.npz') as z:
            assert list(z['ticks']) == [r['tick'] for r in rows]
            frames = z['frames']
        assert len(frames) == len(rows)
        alarms = []
        for i, (frame, row) in enumerate(zip(frames, rows)):
            red, orange = color_counts(frame)
            if 'lava_pixels' in row:
                assert row['lava_pixels'] == red, (seed, row['tick'], red)
            if red < 10:
                continue
            after = i > 0 and rows[i-1]['action'] == 'attempt' and row['tick']-rows[i-1]['tick'] == 4
            alarms.append(dict(tick=row['tick'], red=red, orange=orange, action=row['action'],
                               check_again=after and orange == 0))
        report['course'][seed] = dict(frames=len(rows), alarms=alarms)
    for run in ('wood_eval_seeds_10', 'wood_safe_explore_1'):
        with np.load(ROOT / 'diagnostics' / run / '307/frames.npz') as z:
            frames, ticks = z['frames'], z['ticks']
        assert len(frames) == len(ticks)
        alarms = []
        for frame, tick in zip(frames, ticks):
            red, orange = color_counts(frame)
            if red >= 10:
                alarms.append(dict(tick=int(tick), red=red, orange=orange))
        report['controls'][run + '/307'] = dict(frames=len(frames), alarms=alarms)
    (OUT / 'flash_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report)


if __name__ == '__main__':
    main()
