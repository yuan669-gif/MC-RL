"""Create the YOLO 02 split manifest from the prepared local artifacts."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PUB = HERE / 'public6'
LOCAL = HERE / 'local_yolo02'
LOCAL_BG = HERE / 'local_yolo02_bg'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
PUBLIC_SCENE_SPLIT = {0: 'train', 1: 'train', 2: 'train', 3: 'train', 4: 'train',
                      5: 'train', 6: 'train', 7: 'test', 8: 'cal', 9: 'test'}
YOLO01_TRAIN = (9010, 9011, 9012, 9210, 9211, 9212)
YOLO01_LEGACY = (9020, 9030, 9031, 9220, 9230, 9231)
NEW_SPLIT = {9410: 'train', 9411: 'train', 9412: 'cal', 9413: 'cal', 9414: 'test', 9415: 'test'}
NEW_BG_SPLIT = {9420: 'train', 9421: 'cal', 9422: 'cal', 9423: 'test', 9424: 'test'}


def main():
    pub = json.loads((PUB / 'manifest.json').read_text())
    sprites_by_scene = defaultdict(Counter)
    for r in pub['sprites_info']:
        sprites_by_scene[r['scene']][r['species']] += 1
    backgrounds_by_scene = Counter(r['scene'] for r in pub['background_info'])
    rows = []
    for scene in range(10):
        split = PUBLIC_SCENE_SPLIT[scene]
        rows.append(dict(split=split, source='public_minecraft_mobs', group_key=f'public:scene:{scene}',
                         unit='sprites', n=sum(sprites_by_scene[scene].values()),
                         n_backgrounds=backgrounds_by_scene[scene],
                         class_counts=json.dumps({k: sprites_by_scene[scene][k] for k in CLASSES}),
                         map_or_source='scene', notes='public scene; same scene never crosses splits'))
    old = []
    for seed in YOLO01_TRAIN:
        # all old maps are training maps
        p = BASE / f'{seed}.npz' if seed < 9200 else BASE / 'edges_01' / f'{seed}.npz'
        import numpy as np
        with np.load(p, allow_pickle=True) as z:
            if seed < 9200:
                cnt = Counter(z['species'].tolist())
                groups = Counter(z['group'].tolist())
                frames = len(z['species'])
            else:
                cnt = {}
                groups = Counter(z['band'].tolist())
                frames = len(z['band'])
        rows.append(dict(split='train', source='yolo01_local_controlled', group_key=f'yolo01:map:{seed}',
                         unit='frames', n=frames, n_backgrounds=frames if seed >= 9200 else sum(v for k, v in groups.items() if k in ('wall', 'open')),
                         class_counts=json.dumps({k: int(cnt.get(k, 0)) for k in CLASSES}),
                         map_or_source='map', notes='existing YOLO01 controlled training map; no new data',
                         groups=json.dumps(dict(groups))))
    for seed in YOLO01_LEGACY:
        p = BASE / f'{seed}.npz' if seed < 9200 else BASE / 'edges_01' / f'{seed}.npz'
        import numpy as np
        with np.load(p, allow_pickle=True) as z:
            if seed < 9200:
                cnt = Counter(z['species'].tolist())
                frames = len(z['species'])
            else:
                cnt = {}
                frames = len(z['band'])
        rows.append(dict(split='legacy', source='yolo01_local_controlled', group_key=f'yolo01:map:{seed}',
                         unit='frames', n=frames, n_backgrounds=frames if seed >= 9200 else '',
                         class_counts=json.dumps({k: int(cnt.get(k, 0)) for k in CLASSES}),
                         map_or_source='map', notes='YOLO01 train/cal/test holdout preserved for legacy comparison only'))
    for seed, split in NEW_SPLIT.items():
        meta = json.loads((LOCAL / f'{seed}.json').read_text())
        rows.append(dict(split=split, source='yolo02_local_controlled', group_key=f'new:map:{seed}',
                         unit='frames', n=meta['frames'], n_backgrounds=0,
                         class_counts=json.dumps({k: meta['species'].get(k, 0) for k in CLASSES}),
                         map_or_source='map', notes='new non-course controlled map; whole map one split',
                         groups=json.dumps(meta['groups'])))
    for seed, split in NEW_BG_SPLIT.items():
        meta = json.loads((LOCAL_BG / f'{seed}.json').read_text())
        rows.append(dict(split=split, source='yolo02_local_continuous_hardbg', group_key=f'new:bgmap:{seed}',
                         unit='frames', n=meta['frames'], n_backgrounds=meta['frames'],
                         class_counts=json.dumps({k: 0 for k in CLASSES}),
                         map_or_source='map', notes='continuous hard background scans; no objects',
                         groups=json.dumps(meta['groups'])))
    keys = ['split', 'source', 'group_key', 'unit', 'n', 'n_backgrounds', 'class_counts',
            'map_or_source', 'groups', 'notes']
    with (HERE / 'split_manifest.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    summary = defaultdict(Counter)
    for r in rows:
        summary[r['split']]['groups'] += 1
        summary[r['split']]['units'] += int(r['n'])
        if r['n_backgrounds'] not in ('', None):
            summary[r['split']]['background_units'] += int(r['n_backgrounds'])
    manifest = dict(
        primary_split=dict(
            train=dict(public_scenes=[0, 1, 2, 3, 4, 5, 6], yolo01_maps=list(YOLO01_TRAIN),
                       new_maps=[9410, 9411], new_bg_maps=[9420]),
            cal=dict(public_scene=8, yolo01_maps=[], new_maps=[9412, 9413], new_bg_maps=[9421, 9422]),
            test=dict(public_scenes=[7, 9], yolo01_maps=[], new_maps=[9414, 9415], new_bg_maps=[9423, 9424]),
        ),
        legacy_diagnostic=dict(yolo01_maps=list(YOLO01_LEGACY),
                               note='not used for YOLO02 calibration or primary test; preserved for comparisons'),
        excluded=dict(
            course_maps=[11, 23, 47, 83, 149, 211, 307, 401, 503, 607],
            natural_field_dirs=['field_01', 'field_02', 'field_03'],
            low_res_unlabeled_pilots='pilot_02..pilot_09 (64x64), flock (64x64)',
            note='course maps only diagnostic; field data unlabeled; old pilots/flock low-res unlabeled',
        ),
        warning=('YOLO01 training consumed the prepared public material from both local public shards without '
                 'scene holdout. If YOLO02 is warm-started from YOLO01 weights, public scenes 7/8/9 are not '
                 'independent of that initialization; use only new local maps (9412-9415) for clean validation '
                 'or train YOLO02 from scratch for the public scene split.'),
        public_scene_split=PUBLIC_SCENE_SPLIT,
        headings=keys, rows=rows, summary={k: dict(v) for k, v in summary.items()},
        counts={
            'public': pub['counts'], 'public_by_split': pub['counts_by_split'],
            'public_backgrounds': len(pub['background_info']),
            'new_animal_frames': sum(json.loads((LOCAL / f'{s}.json').read_text())['frames'] for s in NEW_SPLIT),
            'new_animal_objects': sum(json.loads((LOCAL / f'{s}.json').read_text())['objects'] for s in NEW_SPLIT),
            'new_bg_frames': sum(json.loads((LOCAL_BG / f'{s}.json').read_text())['frames'] for s in NEW_BG_SPLIT),
        },
    )
    (HERE / 'split_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest['counts'], indent=2))
    print('rows', len(rows), 'summary', manifest['summary'])


if __name__ == '__main__':
    main()
