"""Inventory the two locally downloaded Minecraft Mobs train shards.

Run on Windows with Dofbot Python (pyarrow available).  Read-only audit; no
download and no image decoding.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[1]
EXT = BASE / 'external_mobs'
OUT = Path(__file__).resolve().parent
FILES = sorted(EXT.glob('train-*-of-00035.parquet'))
COLS = ['objects', 'split', 'dimension', 'underwater', 'aerial', 'spot_id', 'scene',
        'image_id', 'file_name', 'capture', 'time', 'biome', 'empty',
        'has_clean_plate', 'clean_placed_left']


def ok(obj):
    return (not obj['iscrowd'] and not obj['too_dark'] and not obj['invisible']
            and obj['area'] >= 180 and obj['truncated'] <= .45 and obj['visibility'] >= .35)


def main():
    raw = Counter()
    qualified = Counter()
    rows_with_qualified = Counter()
    spots = defaultdict(set)
    scenes = defaultdict(set)
    images = defaultdict(set)
    shards = defaultdict(set)
    frames = 0
    frame_shards = Counter()
    object_fields = ('area', 'truncated', 'visibility', 'distance')
    stats = defaultdict(list)
    row_categories = Counter()
    cooccurrence = Counter()
    group_wolf_rows = 0
    chicken_rows = 0
    wolf_rows = 0
    spots_per_class = defaultdict(Counter)
    captures = Counter()
    scenes_capture = Counter()
    clean_plates = Counter()
    for f in FILES:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8, columns=COLS, use_threads=False):
            for row in batch.to_pylist():
                assert row['split'] == 'train'
                frames += 1
                frame_shards[f.name] += 1
                if row['dimension'] != 'overworld' or row['aerial'] or row['underwater']:
                    continue
                objs = row['objects'] or []
                cats = []
                for obj in objs:
                    kind = obj['category']
                    raw[kind] += 1
                    if ok(obj):
                        qualified[kind] += 1
                        cats.append(kind)
                        spots[kind].add(row['spot_id'])
                        scenes[kind].add(row['scene'])
                        images[kind].add(row['image_id'])
                        shards[kind].add(f.name)
                        for field in object_fields:
                            stats[(kind, field)].append(obj[field])
                if cats:
                    row_categories[tuple(sorted(cats))] += 1
                for kind in set(cats):
                    rows_with_qualified[kind] += 1
                    spots_per_class[kind][row['spot_id']] += 1
                if cats.count('wolf') >= 2:
                    group_wolf_rows += 1
                if 'chicken' in cats:
                    chicken_rows += 1
                if 'wolf' in cats:
                    wolf_rows += 1
                cooccurrence[tuple(sorted(set(cats)))] += 1
                captures[row['capture']] += 1
                scenes_capture[(row['scene'], row['capture'])] += 1
                clean_plates['has_clean_plate' if row['has_clean_plate'] else 'no_clean_plate'] += 1
    result = dict(
        files=[f.name for f in FILES],
        frames=frames, frames_by_shard=dict(frame_shards),
        split_values=['train'],
        source_column_stats=dict(
            capture_unique=len(captures), captures=captures.most_common(40),
            clean_plates=dict(clean_plates),
            unique_scene_capture=len(scenes_capture),
        ),
        raw_objects=dict(raw), qualified_objects=dict(qualified),
        rows_with_qualified=dict(rows_with_qualified),
        images_with_qualified={k: len(v) for k, v in images.items()},
        spots_with_qualified={k: len(v) for k, v in spots.items()},
        scenes_with_qualified={k: len(v) for k, v in scenes.items()},
        shards_with_qualified={k: sorted(v) for k, v in shards.items()},
        qualified_rows_per_spot_quantiles={
            k: dict(n=len(v), max=max(v.values()), mean=sum(v.values()) / len(v))
            for k, v in spots_per_class.items()
        },
        stats={
            f'{k}/{field}': (sorted(v)[len(v)//2], min(v), max(v), len(v))
            for (k, field), v in stats.items()
        },
        group_rows=dict(group_wolf_rows=group_wolf_rows, chicken_rows=chicken_rows,
                        wolf_rows=wolf_rows),
        cooccurrence_top=[(list(k), n) for k, n in cooccurrence.most_common(30)],
        row_category_patterns=[(list(k), n) for k, n in row_categories.most_common(30)],
        note='qualified means area>=180, not crowd/dark/invisible, truncated<=.45, visibility>=.35; '
             'no image decoding; only two local shards of 35',
    )
    (OUT / 'public_shards_audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
