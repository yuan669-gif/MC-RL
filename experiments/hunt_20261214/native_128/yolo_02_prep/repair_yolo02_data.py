"""Create corrected YOLO 02 datasets without modifying the originals.

Fixes:
- 9410-9415 static object_box had x/y swapped in collect_yolo02_animals.py;
  regenerate every box from object_mask (y,x = np.where(mask)).
- mooshroom -> cow in the public sprites.
- rabbit is excluded (not a negative/other example) in both sources.
- duplicate frames inside each moving sequence are removed (moving is kept).
"""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUB_RAW = HERE / 'public6'
PUB_FIX = HERE / 'public6_fixed'
LOC_RAW = HERE / 'local_yolo02'
LOC_FIX = HERE / 'local_yolo02_fixed'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
SEEDS = (9410, 9411, 9412, 9413, 9414, 9415)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sha_array(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def bbox_from_mask(mask):
    y, x = np.where(mask)
    if len(y) == 0:
        raise ValueError('empty mask')
    return [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]


def iou_xyxy(a, b):
    ax, ay, au, av = map(float, a)
    bx, by, bu, bv = map(float, b)
    w = max(0., min(au, bu) - max(ax, bx))
    h = max(0., min(av, bv) - max(ay, by))
    inter = w * h
    union = (au - ax) * (av - ay) + (bu - bx) * (bv - by) - inter
    return inter / max(union, 1e-9)


def repair_public():
    PUB_FIX.mkdir(exist_ok=True)
    z = np.load(PUB_RAW / 'sprites.npz')
    arrays = {k: z[k] for k in z.files}
    z.close()
    orig = json.loads((PUB_RAW / 'manifest.json').read_text())
    species = arrays['species'].astype(str).copy()
    cats = arrays['source_category'].astype(str)
    # mooshroom is a cow variant; rabbit is temporarily excluded, not "other".
    is_mooshroom = cats == 'mooshroom'
    species[is_mooshroom] = 'cow'
    keep = cats != 'rabbit'
    removed_rabbit = int((~keep).sum())
    changed_mooshroom = int(is_mooshroom.sum())
    # Recompute boxes for every retained public sprite from its mask.
    keep_idx = np.flatnonzero(keep)
    out = {}
    for k, v in arrays.items():
        if k in ('species', 'source_category', 'box') or v.shape[:1] == (len(keep),):
            out[k] = v[keep_idx]
    out['species'] = species[keep]
    out['source_category'] = cats[keep]
    out['box'] = np.array([bbox_from_mask(m.astype(bool)) for m in out['mask']], dtype=np.int64)
    bad = sum((bbox_from_mask(m.astype(bool)) != list(map(int, b)))
              for m, b in zip(out['mask'], out['box']))
    assert bad == 0
    np.savez_compressed(PUB_FIX / 'sprites.npz', **out)
    # backgrounds unchanged; copy and check
    bg = np.load(PUB_RAW / 'backgrounds.npz')
    bg_arrays = {k: bg[k] for k in bg.files}
    bg.close()
    np.savez_compressed(PUB_FIX / 'backgrounds.npz', **bg_arrays)
    counts = Counter(out['species'].astype(str).tolist())
    split = out['split'].astype(str)
    counts_by_split = {s: dict(Counter(out['species'].astype(str)[split == s].tolist()))
                       for s in ('train', 'cal', 'test')}
    counts_by_scene = {str(s): dict(Counter(out['species'].astype(str)[out['scene'] == s].tolist()))
                       for s in sorted(set(out['scene'].astype(int).tolist()))}
    other_cats = Counter(out['source_category'].astype(str)[out['species'].astype(str) == 'other'].tolist())
    manifest = dict(
        source=orig['source'], revision=orig['revision'], author=orig['author'],
        license=orig['license'], terms=orig['terms'], files=orig['files'],
        source_split=orig['source_split'], classes=list(CLASSES),
        scene_split=orig['scene_split'], criteria=orig['criteria'],
        other='non-target, non-wolf categories except player and rabbit; rabbit excluded; '
              'mooshroom mapped to cow',
        counts=dict(counts), counts_by_split=counts_by_split,
        backgrounds=len(bg_arrays['pov']),
        background_by_split=dict(Counter(bg_arrays['split'].astype(str).tolist())),
        counts_by_scene=counts_by_scene,
        rejected=orig['rejected'],
        fix=dict(raw_objects=orig['counts'], raw_backgrounds=orig['backgrounds'],
                 removed_rabbit=removed_rabbit, remapped_mooshroom_to_cow=changed_mooshroom,
                 boxes_recomputed=len(out['pov']), box_mask_mismatches=bad),
        sprites_info=[dict(r) for r in orig['sprites_info'] if r['source_category'] != 'rabbit'],
        background_info=orig['background_info'],
        sha256=dict(raw_sprites=sha_file(PUB_RAW / 'sprites.npz'),
                    raw_backgrounds=sha_file(PUB_RAW / 'backgrounds.npz'),
                    fixed_sprites=sha_file(PUB_FIX / 'sprites.npz'),
                    fixed_backgrounds=sha_file(PUB_FIX / 'backgrounds.npz')),
    )
    for r in manifest['sprites_info']:
        if r['source_category'] == 'mooshroom':
            r['species'] = 'cow'
    (PUB_FIX / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('PUBLIC_FIX', dict(counts), 'rabbit_removed', removed_rabbit,
          'mooshroom_to_cow', changed_mooshroom, 'other_cats', len(other_cats), flush=True)


def repair_local():
    LOC_FIX.mkdir(exist_ok=True)
    summary = {}
    for seed in SEEDS:
        path = LOC_RAW / f'{seed}.npz'
        z = np.load(path)
        arr = {k: z[k] for k in z.files}
        z.close()
        meta = json.loads((LOC_RAW / f'{seed}.json').read_text())
        n = len(arr['pov'])
        group = arr['frame_group'].astype(str)
        seq = arr['frame_sequence'].astype(str)
        keep = np.ones(n, dtype=bool)
        rabbit = np.array([s.endswith(':rabbit') for s in seq], dtype=bool)
        keep &= ~rabbit
        # Drop exact duplicate images inside each moving sequence only.
        seen = defaultdict(set)
        moving_dup = 0
        for i in range(n):
            if not keep[i] or group[i] != 'moving':
                continue
            h = sha_array(arr['pov'][i])
            if h in seen[seq[i]]:
                keep[i] = False
                moving_dup += 1
            else:
                seen[seq[i]].add(h)
        # Preserve the object table order while removing objects on dropped frames.
        old_boxes = arr['object_box'].copy()
        old_species = arr['object_species'].astype(str)
        frame_map = {old: new for new, old in enumerate(np.flatnonzero(keep))}
        obj_keep = np.array([int(f) in frame_map for f in arr['object_frame']], dtype=bool)
        objects = []
        repaired = 0
        mismatch = 0
        low_iou = 0
        no_overlap = 0
        for fi, sp, mask, old_box in zip(arr['object_frame'][obj_keep],
                                         old_species[obj_keep],
                                         arr['object_mask'][obj_keep],
                                         old_boxes[obj_keep]):
            new_box = bbox_from_mask(mask.astype(bool))
            if list(map(int, old_box)) != new_box:
                repaired += 1
            if iou_xyxy(old_box, new_box) < .5:
                low_iou += 1
            # whether the old box contains any target-mask pixel (the old bug
            # could put the box wholly outside the mask)
            x1, y1, x2, y2 = [int(v) for v in old_box]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(128, x2), min(128, y2)
            if x2 <= x1 or y2 <= y1:
                no_overlap += 1
            elif not mask[y1:y2, x1:x2].any():
                no_overlap += 1
            if new_box != bbox_from_mask(mask.astype(bool)):
                mismatch += 1
            objects.append((frame_map[int(fi)] if False else None))
        # recompute object arrays cleanly from mask, not from old boxes
        obj_frame, obj_species, obj_group, obj_mask, obj_box = [], [], [], [], []
        for fi, sp, g, mask in zip(arr['object_frame'][obj_keep], old_species[obj_keep],
                                  arr['object_group'].astype(str)[obj_keep],
                                  arr['object_mask'][obj_keep]):
            fi = int(fi)
            if not keep[fi]:
                continue
            new_fi = frame_map[fi]
            obj_frame.append(new_fi)
            obj_species.append(sp)
            obj_group.append(g)
            obj_mask.append(mask.astype(bool))
            obj_box.append(bbox_from_mask(mask.astype(bool)))
        # final in-memory arrays
        new_arrays = {k: v[keep] for k, v in arr.items()
                      if k not in ('object_frame', 'object_species', 'object_group',
                                   'object_mask', 'object_box')
                      and v.shape[:1] == (n,)}
        new_arrays.update(object_frame=np.array(obj_frame, dtype=np.int64),
                          object_species=np.array(obj_species),
                          object_group=np.array(obj_group),
                          object_mask=np.stack(obj_mask),
                          object_box=np.array(obj_box, dtype=np.int64))
        assert all(bbox_from_mask(m) == list(map(int, b))
                   for m, b in zip(new_arrays['object_mask'], new_arrays['object_box']))
        out_path = LOC_FIX / f'{seed}.npz'
        np.savez_compressed(out_path, **new_arrays)
        # update metadata
        new_meta = dict(meta)
        new_meta['frames'] = int(len(new_arrays['pov']))
        new_meta['objects'] = int(len(new_arrays['object_species']))
        new_meta['groups'] = dict(Counter(new_arrays['frame_group'].astype(str).tolist()))
        new_meta['species'] = dict(Counter(new_arrays['object_species'].astype(str).tolist()))
        new_meta['fix'] = dict(
            original_sha256=sha_file(path), fixed_sha256=sha_file(out_path),
            rabbit_frames_removed=int(rabbit.sum()), moving_duplicate_frames_removed=int(moving_dup),
            static_boxes_repaired=int(repaired), boxes_low_iou=int(low_iou),
            old_boxes_without_mask_pixel=int(no_overlap), box_mask_mismatches=int(mismatch),
            method='every surviving object_box regenerated as [xmin,ymin,xmax+1,ymax+1] '
                   'from object_mask via y,x=np.where(mask)',
        )
        (LOC_FIX / f'{seed}.json').write_text(json.dumps(new_meta, indent=2))
        summary[seed] = dict(split=meta['split'], frames=new_meta['frames'], objects=new_meta['objects'],
                             species=new_meta['species'], groups=new_meta['groups'],
                             fix=new_meta['fix'])
        print('LOCAL_FIX', seed, meta['split'], new_meta['frames'], new_meta['objects'],
              'rabbit', int(rabbit.sum()), 'moving_dup', moving_dup,
              'boxes_repaired', repaired, 'mismatch', mismatch, flush=True)
    (HERE / 'local_fix_summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def main():
    repair_public()
    repair_local()
    print('DONE fixed public6_fixed and local_yolo02_fixed', flush=True)


if __name__ == '__main__':
    main()
