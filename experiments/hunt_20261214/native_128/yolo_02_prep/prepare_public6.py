"""Build the YOLO 02 six-class public supplement from the two local shards.

Classes: cow, pig, sheep, chicken, wolf, other.
- Targets/chicken/wolf use the same area/visibility quality rules as YOLO 01.
- other = every non-target, non-wolf category except 'player' (including rabbit).
- Scene groups: 0-6 train, 8 calibration, 7/9 held-out test.  No public scene
  is allowed to cross these sets.
Run on Windows with the Dofbot Python (pyarrow); no downloads and no network.
"""
from collections import Counter, defaultdict
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXT = BASE / 'external_mobs'
OUT = HERE / 'public6'
FILES = sorted(EXT.glob('train-*-of-00035.parquet'))
COLS = ['image', 'clean_plate', 'objects', 'split', 'dimension', 'underwater', 'aerial',
        'spot_id', 'scene', 'image_id', 'time', 'has_clean_plate', 'clean_placed_left',
        'empty', 'file_name']
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
TARGETS = frozenset(CLASSES[:4])
EXCLUDE_OTHER = {'player'}
SCENE_SPLIT = {0: 'train', 1: 'train', 2: 'train', 3: 'train', 4: 'train', 5: 'train',
               6: 'train', 7: 'test', 8: 'cal', 9: 'test'}
RNG = np.random.default_rng(1215)


def rgb(row, key):
    return Image.open(io.BytesIO(row[key]['bytes'])).convert('RGB')


def decode(obj):
    seg = obj['segmentation']
    counts, n, shift = [], 0, 0
    for ch in seg['counts']:
        val = ord(ch) - 48
        assert 0 <= val < 64
        n |= (val & 31) << shift
        shift += 5
        if val & 32:
            continue
        if val & 16:
            n -= 1 << shift
        if len(counts) >= 3:
            n += counts[-2]
        assert n >= 0
        counts.append(n)
        n, shift = 0, 0
    assert shift == 0 and sum(counts) == np.prod(seg['size'])
    mask = np.repeat(np.arange(len(counts), dtype=np.uint8) % 2, counts).reshape(seg['size'], order='F')
    y, x = np.nonzero(mask)
    assert len(y) == obj['area']
    assert [x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1] == obj['bbox']
    return Image.fromarray(mask * 255)


def small(im, box):
    return np.array(im.crop(box).resize((128, 128), Image.Resampling.BOX))


def ok(obj):
    return (not obj['iscrowd'] and not obj['too_dark'] and not obj['invisible']
            and obj['area'] >= 180 and obj['truncated'] <= .45 and obj['visibility'] >= .35)


def main():
    OUT.mkdir(exist_ok=True)
    stats = Counter()
    rejected = Counter()
    sprites, smasks, sinfo = [], [], []
    bgs, bginfo = [], []
    by_scene = defaultdict(Counter)
    seen = set()
    for f in FILES:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8, columns=COLS, use_threads=False):
            for row in batch.to_pylist():
                assert row['split'] == 'train'
                stats['frames'] += 1
                if row['dimension'] != 'overworld' or row['aerial'] or row['underwater']:
                    continue
                scene = int(row['scene'])
                split = SCENE_SPLIT[scene]
                # Background/clean plate: one 128 crop per row; all non-night rows.
                if row['time'] != 'night':
                    if row['empty'] and not row['objects']:
                        bgim = rgb(row, 'image')
                    elif row['has_clean_plate'] and row['clean_placed_left'] == 0:
                        bgim = rgb(row, 'clean_plate')
                    else:
                        bgim = None
                    if bgim is not None:
                        assert bgim.size == (1280, 720)
                        x0 = int(RNG.integers(561))
                        bgs.append(small(bgim, (x0, 0, x0 + 720, 720)))
                        bginfo.append(dict(image_id=row['image_id'], file_name=row['file_name'],
                                          spot_id=row['spot_id'], scene=scene, split=split,
                                          time=row['time'], x0=x0))
                        stats['backgrounds'] += 1
                image = None
                for obj in row['objects'] or []:
                    kind = obj['category']
                    if kind in EXCLUDE_OTHER:
                        rejected['player'] += 1
                        continue
                    if kind in TARGETS or kind == 'wolf':
                        yolo_kind = kind
                    else:
                        yolo_kind = 'other'
                    if not ok(obj):
                        rejected['quality'] += 1
                        continue
                    mask = decode(obj)
                    if image is None:
                        image = rgb(row, 'image')
                    assert image.size == mask.size == (1280, 720)
                    x, y, w, h = map(int, obj['bbox'])
                    if min(w, h) < 7:
                        rejected['too_small'] += 1
                        continue
                    crop = image.crop((x, y, x + w, y + h))
                    cut = mask.crop((x, y, x + w, y + h))
                    scale = min(1., 96. / max(w, h))
                    size = (max(2, round(w * scale)), max(2, round(h * scale)))
                    crop = crop.resize(size, Image.Resampling.BOX)
                    cut = np.asarray(cut.resize(size, Image.Resampling.BOX)) >= 128
                    if cut.sum() < 45:
                        rejected['tiny128'] += 1
                        continue
                    im96 = np.zeros((96, 96, 3), np.uint8)
                    m96 = np.zeros((96, 96), bool)
                    im96[:size[1], :size[0]] = np.asarray(crop)
                    m96[:size[1], :size[0]] = cut
                    sprites.append(im96)
                    smasks.append(m96)
                    key = (row['image_id'], obj['id'])
                    assert key not in seen
                    seen.add(key)
                    rec = dict(image_id=row['image_id'], obj_id=obj['id'], spot_id=row['spot_id'],
                               scene=scene, split=split, source_category=kind, species=yolo_kind,
                               time=row['time'], area=obj['area'], bbox=obj['bbox'])
                    sinfo.append(rec)
                    stats['sprites'] += 1
                    by_scene[scene][yolo_kind] += 1
    assert all(k in TARGETS or k == 'wolf' or k == 'other' for k in by_scene[0])
    classes = np.array([r['species'] for r in sinfo])
    counts = Counter(classes.tolist())
    counts_by_split = {split: dict(Counter(r['species'] for r in sinfo if r['split'] == split))
                       for split in ('train', 'cal', 'test')}
    np.savez_compressed(OUT / 'sprites.npz', pov=np.stack(sprites), mask=np.stack(smasks),
                        species=classes, source_category=np.array([r['source_category'] for r in sinfo]),
                        image_id=np.array([r['image_id'] for r in sinfo]),
                        obj_id=np.array([r['obj_id'] for r in sinfo]),
                        spot_id=np.array([r['spot_id'] for r in sinfo]),
                        scene=np.array([r['scene'] for r in sinfo]),
                        split=np.array([r['split'] for r in sinfo]),
                        time=np.array([r['time'] for r in sinfo]))
    np.savez_compressed(OUT / 'backgrounds.npz', pov=np.stack(bgs),
                        image_id=np.array([r['image_id'] for r in bginfo]),
                        spot_id=np.array([r['spot_id'] for r in bginfo]),
                        scene=np.array([r['scene'] for r in bginfo]),
                        split=np.array([r['split'] for r in bginfo]),
                        time=np.array([r['time'] for r in bginfo]))
    hashes = {}
    for f in FILES:
        with f.open('rb') as stream:
            hashes[f.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest = dict(
        source='https://huggingface.co/datasets/OlleOltorp/minecraft-mobs',
        revision='be74c8480a9c67adcedf44facd58d556e34c08d3',
        author='OlleOltorp', license='CC BY-NC 4.0',
        terms='https://creativecommons.org/licenses/by-nc/4.0/',
        source_split='train', files=hashes,
        classes=list(CLASSES), scene_split=SCENE_SPLIT,
        criteria='overworld, not aerial/underwater; area>=180, not crowd/dark/invisible, truncated<=.45, '
                 'visibility>=.35; mask>=45 after 96px crop; player excluded from other',
        other='all non-target, non-wolf categories except player; includes rabbit',
        counts=dict(counts), counts_by_split=counts_by_split,
        raw_rows=stats['frames'], backgrounds=len(bgs), background_info=bginfo,
        counts_by_scene={str(k): dict(v) for k, v in sorted(by_scene.items())},
        rejected=dict(rejected), sprites_info=sinfo,
    )
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    # sample sheet by YOLO class: 8 images per target class; 4 examples of other categories
    sheet = Image.new('RGB', (8 * 100, 8 * 100), '#182435')
    draw = ImageDraw.Draw(sheet)
    rng = np.random.default_rng(77)
    for row, k in enumerate(CLASSES):
        ids = np.flatnonzero(classes == k)
        if k == 'other':
            # show a spread of source categories, not just one dominant mob
            cats = sorted({sinfo[i]['source_category'] for i in ids})
            chosen = []
            for cat in cats[:8]:
                pool = [i for i in ids if sinfo[i]['source_category'] == cat]
                chosen.append(int(pool[int(rng.integers(len(pool)))]))
        else:
            chosen = [int(i) for i in ids[np.linspace(0, len(ids) - 1, min(8, len(ids)), dtype=int)]] if len(ids) else []
        for j, i in enumerate(chosen):
            sheet.paste(Image.fromarray(sprites[i]), (j * 100, row * 100))
            draw.text((j * 100 + 2, row * 100 + 96), sinfo[i]['source_category'][:14], fill='white')
    sheet.save(OUT / 'preview.png')
    with (OUT / 'counts.csv').open('w') as f:
        f.write('species,split,count\n')
        for split in ('train', 'cal', 'test'):
            for k in CLASSES:
                f.write(f'{k},{split},{counts_by_split[split].get(k, 0)}\n')
    print(json.dumps(dict(counts=dict(counts), counts_by_split=counts_by_split, backgrounds=len(bgs),
                          rejected=dict(rejected)), indent=2))


if __name__ == '__main__':
    main()
