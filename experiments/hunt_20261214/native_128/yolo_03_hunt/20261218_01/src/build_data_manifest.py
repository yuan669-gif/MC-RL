"""Build the YOLO 03 manifest and strict new-data audit."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent.parent
NEW = RUN / 'data' / 'new'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
COURSE = {11, 23, 47, 83, 149, 211, 307, 401, 503, 607}
SPLIT = {'train': (9860, 9861, 9862, 9863, 9864, 9865, 9866),
         'cal': (9867, 9868), 'test': (9869, 9870, 9871)}


def sha(arr):
    return hashlib.sha256(np.asarray(arr).tobytes()).hexdigest()


def main():
    rows = []
    errors = []
    warnings = []
    hashes = {}
    by_split = defaultdict(Counter)
    seq_split = {}
    all_maps = {}
    for split, seeds in SPLIT.items():
        for seed in seeds:
            path = NEW / f'{seed}.npz'
            if not path.exists():
                errors.append(f'missing map {seed}')
                continue
            all_maps[seed] = split
            z = np.load(path)
            n = len(z['pov'])
            by_frame = defaultdict(list)
            for fi, sp, box in zip(z['object_frame'], z['object_species'], z['object_box']):
                fi = int(fi)
                if str(sp) not in CLASSES:
                    errors.append(f'{seed} frame {fi}: unknown class {sp}')
                by_frame[fi].append((list(map(int, box)), str(sp)))
            for i in range(n):
                fid = str(z['frame_id'][i])
                group = str(z['frame_group'][i])
                role = str(z['frame_role'][i])
                review = str(z['frame_review'][i])
                split_i = str(z['frame_split'][i])
                map_i = int(z['frame_map'][i])
                sequence = str(z['frame_sequence'][i])
                ticks = int(z['frame_tick'][i])
                image = z['pov'][i]
                h = sha(image)
                if split_i != split or map_i != seed:
                    errors.append(f'{fid}: split/map mismatch {split_i}/{map_i}')
                if map_i in COURSE:
                    errors.append(f'{fid}: course seed')
                if sequence in seq_split and seq_split[sequence] != split_i:
                    errors.append(f'{fid}: sequence crosses split {sequence}')
                seq_split[sequence] = split_i
                prev = hashes.get(h)
                if prev is not None and prev[0] != fid:
                    msg = f'duplicate image hash {fid} == {prev[0]}'
                    (errors if prev[1] != split_i else warnings).append(msg)
                hashes[h] = (fid, split_i)
                objs = by_frame[i]
                if role == 'background' and objs:
                    errors.append(f'{fid}: background with objects')
                if role == 'animal' and not objs:
                    errors.append(f'{fid}: animal frame without object')
                if review not in ('controlled_empty', 'difference_mask'):
                    errors.append(f'{fid}: unexpected review {review}')
                for box, sp in objs:
                    x1, y1, x2, y2 = [int(v) for v in box]
                    if not (0 <= x1 < x2 <= 128 and 0 <= y1 < y2 <= 128):
                        errors.append(f'{fid}: illegal box {box}')
                if group not in ('water_empty', 'other_empty', 'water_prey', 'land_prey', 'wolf_other'):
                    errors.append(f'{fid}: unexpected group {group}')
                by_split[split_i][group] += 1
                rows.append(dict(frame_id=fid, map=map_i, split=split_i, source=str(z['frame_source'][i]),
                                 sequence=sequence, tick=ticks, group=group, role=role,
                                 review=review, water_fraction=round(float(z['frame_water_fraction'][i]), 5),
                                 image_sha256=h, objects=json.dumps([[[int(v) for v in b], sp] for b, sp in objs])))
    # Cross-split map check and duplicate IDs.
    ids = [r['frame_id'] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append('duplicate frame_id')
    if set(all_maps) & COURSE:
        errors.append('course seed in maps')
    split_counts = {k: dict(v) for k, v in by_split.items()}
    expected = {
        'train': dict(water_empty=480, other_empty=240, water_prey=240, land_prey=150, wolf_other=90),
        'cal': dict(water_empty=160, other_empty=80, water_prey=80, land_prey=50, wolf_other=30),
        'test': dict(water_empty=160, other_empty=80, water_prey=80, land_prey=50, wolf_other=30),
    }
    for split, exp in expected.items():
        if split_counts.get(split) != exp:
            errors.append(f'{split} counts {split_counts.get(split)} expected {exp}')
    out_csv = RUN / 'manifest.csv'
    with out_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                                ['frame_id', 'map', 'split', 'source', 'sequence', 'tick', 'group',
                                 'role', 'review', 'water_fraction', 'image_sha256', 'objects'])
        writer.writeheader()
        writer.writerows(rows)
    split_json = dict(maps=SPLIT, classes=CLASSES, counts=split_counts,
                      expected=expected, warnings=warnings,
                      old_data=dict(local='yolo_02_prep/local_yolo02_fixed', bg='yolo_02_prep/local_yolo02_bg',
                                    public='yolo_02_prep/public6_fixed',
                                    note='old YOLO 02 maps remain in their original splits'),
                      note='new controlled water maps; 7/2/3 split; first-batch 2,000')
    (RUN / 'split.json').write_text(json.dumps(split_json, indent=2))
    audit = dict(ok=not errors, errors=errors, warnings=warnings, rows=len(rows),
                 maps=all_maps, split_counts=split_counts, classes=CLASSES,
                 duplicate_hashes=len(hashes) != len(rows), source='controlled_water_arena',
                 note='pure backgrounds captured before any summon with mob spawning disabled; '
                      'animal boxes from before/after RGB difference; no detector proposals')
    (RUN / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
