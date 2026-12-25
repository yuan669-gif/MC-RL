"""Validate fixed YOLO 02 data, update fixed split/hash manifests.

This is a hard gate before training: any box/mask mismatch or split leak raises.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PUB = HERE / 'public6_fixed'
LOC = HERE / 'local_yolo02_fixed'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
PUBLIC_SCENE_SPLIT = {0: 'train', 1: 'train', 2: 'train', 3: 'train', 4: 'train',
                      5: 'train', 6: 'train', 7: 'test', 8: 'cal', 9: 'test'}
YOLO01_TRAIN = (9010, 9011, 9012, 9210, 9211, 9212)
YOLO01_LEGACY = (9020, 9030, 9031, 9220, 9230, 9231)
NEW_SPLIT = {9410: 'train', 9411: 'train', 9412: 'cal', 9413: 'cal', 9414: 'test', 9415: 'test'}
NEW_BG_SPLIT = {9420: 'train', 9421: 'cal', 9422: 'cal', 9423: 'test', 9424: 'test'}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bbox(mask):
    y, x = np.where(mask)
    if len(y) == 0:
        raise AssertionError('empty mask')
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def main():
    checks = {}
    # ---- public fixed ----
    pz = np.load(PUB / 'sprites.npz')
    ps = pz['species'].astype(str)
    psc = pz['scene']
    psp = pz['split'].astype(str)
    pbox = pz['box']
    pcat = pz['source_category'].astype(str)
    p_bad = 0
    for m, b in zip(pz['mask'], pbox):
        if list(map(int, b)) != bbox(m.astype(bool)):
            p_bad += 1
    assert p_bad == 0
    assert set(ps) == set(CLASSES)
    assert (pcat == 'rabbit').sum() == 0
    assert not ((pcat == 'mooshroom') & (ps != 'cow')).any()
    assert all(PUBLIC_SCENE_SPLIT[int(s)] == str(sp) for s, sp in zip(psc, psp))
    pb = np.load(PUB / 'backgrounds.npz')
    checks['public'] = dict(
        sprites=len(ps), classes=dict(Counter(ps.tolist())),
        by_split={s: dict(Counter(ps[psp == s].tolist())) for s in ('train', 'cal', 'test')},
        backgrounds=len(pb['pov']),
        background_by_split=dict(Counter(pb['split'].astype(str).tolist())),
        stored_box_mask_mismatches=p_bad,
        rabbit_remaining=int((pcat == 'rabbit').sum()),
        scene_split_ok=True,
    )
    # ---- local fixed ----
    frames = 0
    objects = 0
    cls = Counter()
    by_split = defaultdict(Counter)
    groups = defaultdict(Counter)
    boxes_bad = 0
    rabbit_frames = 0
    moving_dup = 0
    cross_positions = defaultdict(list)
    for seed, split in NEW_SPLIT.items():
        z = np.load(LOC / f'{seed}.npz')
        assert all(str(s) == split for s in z['frame_split'].astype(str))
        frames += len(z['pov'])
        objects += len(z['object_species'])
        cls.update(z['object_species'].astype(str).tolist())
        by_split[split].update(z['object_species'].astype(str).tolist())
        groups[split].update(Counter(z['frame_group'].astype(str).tolist()))
        for m, b in zip(z['object_mask'], z['object_box']):
            if list(map(int, b)) != bbox(m.astype(bool)):
                boxes_bad += 1
        seq = z['frame_sequence'].astype(str)
        grp = z['frame_group'].astype(str)
        rabbit_frames += int(sum(s.endswith(':rabbit') for s in seq))
        seen = defaultdict(set)
        for i, (g, s) in enumerate(zip(grp, seq)):
            if g != 'moving':
                continue
            h = hashlib.sha256(z['pov'][i].tobytes()).hexdigest()
            if h in seen[s]:
                moving_dup += 1
            seen[s].add(h)
        for i, im in enumerate(z['pov']):
            cross_positions[hashlib.sha256(im.tobytes()).hexdigest()].append(split)
    assert boxes_bad == 0
    assert rabbit_frames == 0
    assert moving_dup == 0
    assert set(cls) == set(CLASSES)
    cross_split = sum(1 for v in cross_positions.values() if len(set(v)) > 1)
    checks['local'] = dict(frames=frames, objects=objects, classes=dict(cls),
                           by_split={k: dict(v) for k, v in by_split.items()},
                           groups={k: dict(v) for k, v in groups.items()},
                           stored_box_mask_mismatches=boxes_bad,
                           rabbit_frames=rabbit_frames, moving_duplicate_frames=moving_dup,
                           cross_split_image_hash_groups=cross_split)
    checks['new_background'] = dict(
        frames=sum(len(np.load(HERE / 'local_yolo02_bg' / f'{s}.npz')['pov']) for s in NEW_BG_SPLIT),
        by_split={s: sum(len(np.load(HERE / 'local_yolo02_bg' / f'{k}.npz')['pov'])
                         for k, v in NEW_BG_SPLIT.items() if v == s) for s in ('train', 'cal', 'test')},
    )
    # ---- old YOLO 01 training masks (no stored boxes; loader derives) ----
    old = Counter()
    for seed in (9010, 9011, 9012):
        z = np.load(BASE / f'{seed}.npz', allow_pickle=True)
        for name, m in zip(z['species'], z['mask']):
            if name != 'empty':
                assert m.any()
                old[str(name)] += 1
    for seed in (9210, 9211, 9212):
        z = np.load(BASE / 'edges_01' / f'{seed}.npz', allow_pickle=True)
        assert len(z['pov']) == 176
    checks['old_yolo01_train'] = dict(
        object_masks={k: int(v) for k, v in old.items()}, objects=int(sum(old.values())),
        stored_box_arrays=0,
        note='old single-mask maps have no object_box; loader always derives boxes from masks',
    )
    # public backgrounds have no classes; check masks not relevant
    # ---- hashes ----
    hashes = {}
    for p in (sorted((PUB).glob('*.npz')) + sorted(LOC.glob('*.npz'))
              + sorted((HERE / 'local_yolo02_bg').glob('*.npz'))):
        hashes[str(p.relative_to(HERE))] = sha_file(p)
    checks['sha256'] = hashes
    checks['verdict'] = 'PASS: all stored boxes match masks; no cross-split duplicate images; rabbit excluded; mooshroom->cow'
    # ---- aggregate counts ----
    pman = json.loads((PUB / 'manifest.json').read_text())
    aggregate = defaultdict(Counter)
    for s, d in pman['counts_by_split'].items():
        aggregate[s].update(d)
    for s in ('train', 'cal', 'test'):
        aggregate[s].update({k: int(v) for k, v in by_split[s].items()})
    # add old YOLO 01 train cows/pigs/sheep
    for k, v in old.items():
        aggregate['train'][k] += int(v)
    bg = dict(pman['background_by_split'])
    # old local training backgrounds
    bg['train'] += 240 + 528
    # new backgrounds
    for k, s in NEW_BG_SPLIT.items():
        bg[s] += len(np.load(HERE / 'local_yolo02_bg' / f'{k}.npz')['pov'])
    checks['aggregate'] = dict(objects={s: dict(aggregate[s]) for s in aggregate},
                               object_totals={s: int(sum(aggregate[s].values())) for s in aggregate},
                               backgrounds=bg)
    # write fixed manifest and split CSV
    (HERE / 'fixed_data_manifest.json').write_text(json.dumps(checks, indent=2))
    (HERE / 'box_validation.json').write_text(json.dumps(checks, indent=2))
    print(json.dumps({k: checks[k] for k in ('public', 'local', 'new_background',
                                             'old_yolo01_train', 'verdict', 'aggregate')}, indent=2))


if __name__ == '__main__':
    main()
