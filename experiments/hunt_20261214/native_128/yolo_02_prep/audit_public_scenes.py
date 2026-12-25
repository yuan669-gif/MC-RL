"""Per-scene/spot public-shard counts for target and other classes."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[1]
EXT = BASE / 'external_mobs'
OUT = Path(__file__).resolve().parent
FILES = sorted(EXT.glob('train-*-of-00035.parquet'))
KINDS = ('chicken', 'wolf', 'sheep', 'pig', 'cow', 'goat', 'skeleton', 'creeper', 'zombie',
         'spider', 'fox', 'rabbit', 'horse', 'donkey', 'llama', 'goat')
COLS = ['objects', 'split', 'dimension', 'underwater', 'aerial', 'spot_id', 'scene', 'image_id']


def ok(obj):
    return (not obj['iscrowd'] and not obj['too_dark'] and not obj['invisible']
            and obj['area'] >= 180 and obj['truncated'] <= .45 and obj['visibility'] >= .35)


def main():
    by_scene = defaultdict(Counter)
    spots = defaultdict(set)
    rows = defaultdict(set)
    scene_spots = defaultdict(set)
    scene_rows = Counter()
    for f in FILES:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8, columns=COLS, use_threads=False):
            for row in batch.to_pylist():
                if row['split'] != 'train' or row['dimension'] != 'overworld' or row['aerial'] or row['underwater']:
                    continue
                scene_rows[row['scene']] += 1
                scene_spots[row['scene']].add(row['spot_id'])
                sc = by_scene[row['scene']]
                for obj in row['objects'] or []:
                    k = obj['category']
                    if k in KINDS:
                        sc['raw_' + k] += 1
                        if ok(obj):
                            sc['ok_' + k] += 1
                            spots[(row['scene'], k)].add(row['spot_id'])
                            rows[(row['scene'], k)].add(row['image_id'])
                sc['rows'] += 1
    out = dict(
        scenes={str(s): dict(scene_rows=scene_rows[s], spots=len(scene_spots[s]),
                            counts=dict(by_scene[s]),
                            target_spots={k: len(spots[(s, k)]) for k in KINDS},
                            target_images={k: len(rows[(s, k)]) for k in KINDS})
                for s in sorted(by_scene)},
        note='qualified objects, row counts; target_spots/images are per scene',
    )
    (OUT / 'public_scenes.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
