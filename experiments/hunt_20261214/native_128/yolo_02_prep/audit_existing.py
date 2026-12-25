"""Inventory existing local YOLO/MineRL resources without modifying them."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
HUNT = BASE.parent
OUT = Path(__file__).resolve().parent
CATEGORIES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')


def labeled_inventory():
    rows = []
    for seed in (9010, 9011, 9012, 9020, 9030, 9031):
        with np.load(BASE / f'{seed}.npz', allow_pickle=True) as z:
            species = z['species']
            group = z['group']
            pose = z['pose']
            rows.append(dict(
                kind='yolo01_raw_animal', seed=seed,
                frames=len(species), resolution=list(z['pov'].shape[1:3]),
                labels_available=True,
                classes={k: int((species == k).sum()) for k in ('cow', 'pig', 'sheep', 'empty')},
                groups=dict(Counter(map(str, group))),
                unique_poses=len(set(pose.tolist())),
                ticks_max=int(np.max(z['tick'])),
            ))
    for seed in (9210, 9211, 9212, 9220, 9230, 9231):
        with np.load(BASE / 'edges_01' / f'{seed}.npz', allow_pickle=True) as z:
            rows.append(dict(
                kind='yolo01_hard_background', seed=seed,
                frames=len(z['pov']), resolution=list(z['pov'].shape[1:3]),
                labels_available=True,
                classes={},
                groups=dict(Counter(map(str, z['band']))),
                unique_poses=int(len({tuple(map(float, p)) for p in z['poses']})),
                ticks_max=None,
            ))
    return rows


def other_local():
    out = []
    for path in sorted(HUNT.glob('pilot_*/*/frames.npz')):
        with np.load(path) as z:
            frames = z['frames']
            out.append(dict(path=str(path.relative_to(HUNT.parent.parent)),
                            species_dir=path.parent.name, frames=len(frames),
                            resolution=list(frames.shape[1:3]), labels_available=False,
                            arrays=list(z.files), ticks_max=int(z['ticks'].max()) if 'ticks' in z.files else None,
                            note='MineRL pilot frames only; no masks/boxes'))
    for path in sorted((HUNT / 'pilot_01').glob('*/frames.npz')):
        # already covered by pilot_*; kept explicit for name trace
        pass
    for path in sorted((HUNT / 'flock').glob('world_*.npz')):
        with np.load(path) as z:
            shapes = {k: list(z[k].shape) for k in z.files}
            out.append(dict(path=str(path.relative_to(HUNT.parent.parent)), species_dir='flock',
                            frames=int(z['pov'].shape[0]), resolution=list(z['pov'].shape[1:3]),
                            labels_available=('mask' in z.files), arrays=shapes,
                            ticks_max=int(np.max(z['tick'])), note='legacy 64x64 moving-sheep data'))
    return out


def field_and_unlabeled():
    out = []
    for d in sorted((BASE / 'field_01').glob('*')):
        if not d.is_dir():
            continue
        fs = sorted(d.glob('frames.npz'))
        for path in fs[:1]:
            with np.load(path) as z:
                out.append(dict(path=str(path.relative_to(BASE)), seed_dir=d.name,
                                frames=int(z['frames'].shape[0]), resolution=list(z['frames'].shape[1:3]),
                                labels_available=False, arrays=list(z.files), group='field_01'))
    for name in ('field_02', 'field_03'):
        for d in sorted((BASE / name).glob('*')):
            if not d.is_dir():
                continue
            fs = sorted(d.glob('frames.npz'))
            for path in fs[:1]:
                with np.load(path) as z:
                    out.append(dict(path=str(path.relative_to(BASE)), seed_dir=d.name,
                                    frames=int(z['frames'].shape[0]), resolution=list(z['frames'].shape[1:3]),
                                    labels_available=False, arrays=list(z.files), group=name))
    return out


def main():
    result = dict(
        yolo01_labeled=labeled_inventory(),
        other_local=other_local(),
        unlabeled_field=field_and_unlabeled(),
        public=dict(
            pairs=dict(path='native_128/external_mobs/pairs.npz',
                       species_note='cow/pig/sheep; masks derived from public instances'),
            nonprey=dict(path='native_128/yolo_01/nonprey.npz',
                         species_note='wolf/other sprites; 96x96 crops'),
        ),
        note='Only local controlled 9010-9031/9210-9231 datasets carry per-frame class masks. '
             'Pilots/chickens are 64x64 and unlabeled; field_01/02/03 are unlabeled diagnostics. '
             'No existing local dataset contains chicken or wolf mask labels.',
    )
    (OUT / 'existing_resources.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
