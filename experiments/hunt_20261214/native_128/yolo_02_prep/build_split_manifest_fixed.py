"""Split manifest for the corrected YOLO 02 data (box fix, rabbit excluded,
mooshroom->cow, moving duplicates removed)."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PUB = HERE / 'public6_fixed'
LOCAL = HERE / 'local_yolo02_fixed'
LOCAL_BG = HERE / 'local_yolo02_bg'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
YOLO01_TRAIN = (9010, 9011, 9012, 9210, 9211, 9212)
YOLO01_LEGACY = (9020, 9030, 9031, 9220, 9230, 9231)
NEW_SPLIT = {9410: 'train', 9411: 'train', 9412: 'cal', 9413: 'cal', 9414: 'test', 9415: 'test'}
NEW_BG_SPLIT = {9420: 'train', 9421: 'cal', 9422: 'cal', 9423: 'test', 9424: 'test'}


def main():
    pub = json.loads((PUB / 'manifest.json').read_text())
    rows = []
    for r in pub['sprites_info']:
        pass
    by_scene = {}
    for r in pub['sprites_info']:
        by_scene.setdefault(r['scene'], Counter())[r['species']] += 1
    bg_by_scene = Counter(r['scene'] for r in pub['background_info'])
    for scene in sorted(by_scene):
        split = pub['scene_split'][str(scene)]
        rows.append(dict(split=split, source='public_minecraft_mobs_fixed',
                         group_key=f'public:scene:{scene}', unit='sprites',
                         n=sum(by_scene[scene].values()), n_backgrounds=bg_by_scene[scene],
                         class_counts=json.dumps({k: by_scene[scene][k] for k in CLASSES}),
                         map_or_source='scene', notes='public scene; mooshroom->cow, rabbit removed'))
    for seed in YOLO01_TRAIN:
        p = BASE / f'{seed}.npz' if seed < 9200 else BASE / 'edges_01' / f'{seed}.npz'
        with np.load(p, allow_pickle=True) as z:
            if seed < 9200:
                cnt = Counter(z['species'].tolist()); groups = Counter(z['group'].tolist()); frames = len(z['species'])
            else:
                cnt = {}; groups = Counter(z['band'].tolist()); frames = len(z['band'])
        bg = sum(v for k, v in groups.items() if k in ('wall', 'open')) if seed < 9200 else frames
        rows.append(dict(split='train', source='yolo01_local_controlled', group_key=f'yolo01:map:{seed}',
                         unit='frames', n=frames, n_backgrounds=bg,
                         class_counts=json.dumps({k: int(cnt.get(k, 0)) for k in CLASSES}),
                         map_or_source='map', notes='existing YOLO01 controlled training map',
                         groups=json.dumps(dict(groups))))
    for seed in YOLO01_LEGACY:
        p = BASE / f'{seed}.npz' if seed < 9200 else BASE / 'edges_01' / f'{seed}.npz'
        with np.load(p, allow_pickle=True) as z:
            if seed < 9200:
                cnt = Counter(z['species'].tolist()); frames = len(z['species'])
            else:
                cnt = {}; frames = len(z['band'])
        rows.append(dict(split='legacy', source='yolo01_local_controlled', group_key=f'yolo01:map:{seed}',
                         unit='frames', n=frames, n_backgrounds=frames if seed >= 9200 else '',
                         class_counts=json.dumps({k: int(cnt.get(k, 0)) for k in CLASSES}),
                         map_or_source='map', notes='YOLO01 legacy holdout; not used for YOLO02 selection'))
    for seed, split in NEW_SPLIT.items():
        meta = json.loads((LOCAL / f'{seed}.json').read_text())
        rows.append(dict(split=split, source='yolo02_local_controlled_fixed',
                         group_key=f'new:map:{seed}', unit='frames', n=meta['frames'],
                         n_backgrounds=0,
                         class_counts=json.dumps({k: meta['species'].get(k, 0) for k in CLASSES}),
                         map_or_source='map', notes='fixed boxes; rabbit excluded; moving dedup by sequence',
                         groups=json.dumps(meta['groups'])))
    for seed, split in NEW_BG_SPLIT.items():
        meta = json.loads((LOCAL_BG / f'{seed}.json').read_text())
        rows.append(dict(split=split, source='yolo02_local_continuous_hardbg',
                         group_key=f'new:bgmap:{seed}', unit='frames', n=meta['frames'],
                         n_backgrounds=meta['frames'],
                         class_counts=json.dumps({k: 0 for k in CLASSES}),
                         map_or_source='map', notes='continuous hard background scans; no objects',
                         groups=json.dumps(meta['groups'])))
    keys = ['split', 'source', 'group_key', 'unit', 'n', 'n_backgrounds', 'class_counts',
            'map_or_source', 'groups', 'notes']
    import csv
    with (HERE / 'split_manifest_fixed.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)
    manifest = dict(
        primary_split=dict(
            train=dict(public_scenes=[0, 1, 2, 3, 4, 5, 6], yolo01_maps=list(YOLO01_TRAIN),
                       new_maps=[9410, 9411], new_bg_maps=[9420]),
            cal=dict(public_scene=8, yolo01_maps=[], new_maps=[9412, 9413], new_bg_maps=[9421, 9422]),
            test=dict(public_scenes=[7, 9], yolo01_maps=[], new_maps=[9414, 9415],
                      new_bg_maps=[9423, 9424]),
        ),
        data_dir=dict(public='public6_fixed', local_animals='local_yolo02_fixed',
                      local_background='local_yolo02_bg', raw_public='public6',
                      raw_local='local_yolo02'),
        legacy_diagnostic=dict(yolo01_maps=list(YOLO01_LEGACY),
                               note='not used for YOLO02 calibration/test'),
        public_scene_split=pub['scene_split'],
        headings=keys, rows=rows,
        fixes=dict(boxes='all stored object_box regenerated from object_mask',
                   rabbit='excluded from public and local',
                   mooshroom='mapped to cow',
                   moving='exact duplicate frames removed per moving sequence'),
        note='Training must use public6_fixed and local_yolo02_fixed. Original public6/local_yolo02 preserved.',
    )
    (HERE / 'split_manifest_fixed.json').write_text(json.dumps(manifest, indent=2))
    print('rows', len(rows))


if __name__ == '__main__':
    main()
