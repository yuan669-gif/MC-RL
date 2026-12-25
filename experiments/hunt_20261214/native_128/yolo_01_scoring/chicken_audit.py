"""Chicken availability audit for the next architecture decision.

The frozen yolo_01 has no chicken class; this script only records what data
exists and why chicken cannot be scored in this round.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
try:
    import pyarrow.parquet as pq
except ModuleNotFoundError:
    pq = None

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
EXT = HERE.parent / 'external_mobs'
PILOT_ROOT = PROJECT


def main():
    out = dict(
        frozen_classes=['cow', 'pig', 'sheep', 'wolf', 'other'],
        frozen_has_chicken=False,
        yolo_training_fit_has_chicken=False,
        note='chicken is not in any local yolo_01 fit/cal/test labels and has no output head',
    )
    # Local old pilot clips (64x64, frames only; no masks in these arrays).
    chicken_files = []
    for p in sorted(PILOT_ROOT.glob('pilot_*/Chicken/frames.npz')):
        with np.load(p) as z:
            chicken_files.append(dict(path=str(p.relative_to(PROJECT.parents[1])),
                                      frames=int(z['frames'].shape[0]),
                                      shape=list(z['frames'].shape[1:])))
    out['old_pilot_chicken'] = chicken_files
    # Native yolo pilot has only pilot_01 cow/pig/sheep; check for chicken there.
    native_chicken = list((HERE.parent / 'pilot_01').glob('**/Chicken/frames.npz'))
    out['native_pilot_chicken'] = [str(p) for p in native_chicken]
    # Public train shards: count categories and qualifying chicken objects.
    files = sorted(EXT.glob('train-*-of-00035.parquet'))
    if pq is None:
        out['public'] = dict(files=[f.name for f in files],
                             notes='pyarrow is unavailable in this environment; raw category counts not scanned. '
                                   'external_mobs/pairs.npz contains only prepared cow/pig/sheep sprites.')
    else:
        cats = Counter()
        qualified = Counter()
        frames = 0
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=8,
                    columns=['objects', 'split', 'dimension', 'underwater', 'aerial'], use_threads=False):
                for row in batch.to_pylist():
                    assert row['split'] == 'train'
                    frames += 1
                    if row['dimension'] != 'overworld' or row['underwater'] or row['aerial']:
                        continue
                    for obj in row['objects']:
                        kind = obj['category']
                        cats[kind] += 1
                        if kind != 'chicken':
                            continue
                        if (not obj['iscrowd'] and not obj['too_dark'] and not obj['invisible']
                                and obj['area'] >= 180 and obj['truncated'] <= .45
                                and obj['visibility'] >= .35):
                            qualified['chicken'] += 1
        out['public'] = dict(files=[f.name for f in files], frames=frames,
                             categories=dict(cats), qualified=dict(qualified),
                             qualified_criteria='area>=180, not crowd/dark/invisible, truncated<=.45, visibility>=.35')
    # Existing local yolo_01 classes and labels.
    out['public_pairs_species'] = 'cow/pig/sheep only (pairs.npz)'
    out['external_other_categories'] = json.loads((HERE.parent / 'yolo_01' / 'nonprey.json').read_text())['counts']
    (HERE / 'chicken_audit.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
