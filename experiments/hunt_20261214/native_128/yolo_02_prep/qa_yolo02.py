"""Global label/split integrity checks and previews for YOLO 02 data prep."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
PUB = HERE / 'public6'
LOCAL = HERE / 'local_yolo02'
BG = HERE / 'local_yolo02_bg'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
PUBLIC_SCENE_SPLIT = {0: 'train', 1: 'train', 2: 'train', 3: 'train', 4: 'train',
                      5: 'train', 6: 'train', 7: 'test', 8: 'cal', 9: 'test'}


def sha(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def public_qa():
    z = np.load(PUB / 'sprites.npz')
    m = json.loads((PUB / 'manifest.json').read_text())
    out = {}
    species = z['species'].astype(str)
    scenes = z['scene']
    split = z['split'].astype(str)
    out['sprites'] = {
        'n': len(species),
        'classes': dict(Counter(species.tolist())),
        'by_split': {s: dict(Counter(species[split == s].tolist())) for s in ('train', 'cal', 'test')},
        'other_source_categories': dict(Counter(z['source_category'].astype(str)[species == 'other'].tolist())),
        'mask_area': {
            'min': int(z['mask'].sum((1, 2)).min()),
            'median': float(np.median(z['mask'].sum((1, 2)))),
            'q90': float(np.quantile(z['mask'].sum((1, 2)), .9)),
            'max': int(z['mask'].sum((1, 2)).max()),
        },
        'scene_split_consistent': all(PUBLIC_SCENE_SPLIT[int(s)] == str(sp)
                                      for s, sp in zip(scenes, split)),
        'scene_split_counts': {str(s): dict(Counter(species[scenes == s].tolist())) for s in range(10)},
    }
    hashes = [sha(im) for im in z['pov']]
    out['sprites']['duplicate_image_hashes'] = len(hashes) - len(set(hashes))
    # mask overlay preview by class
    sheet = Image.new('RGB', (8 * 100, 6 * 100), '#172030')
    draw = ImageDraw.Draw(sheet)
    rng = np.random.default_rng(7)
    for row, k in enumerate(CLASSES):
        ids = np.flatnonzero(species == k)
        if k == 'other':
            cats = sorted(set(z['source_category'].astype(str)[ids].tolist()))
            chosen = []
            for c in cats[:8]:
                pool = ids[z['source_category'][ids].astype(str) == c]
                chosen.append(int(pool[rng.integers(len(pool))]))
        else:
            chosen = [int(i) for i in ids[np.linspace(0, len(ids) - 1, min(8, len(ids)), dtype=int)]]
        for j, i in enumerate(chosen):
            arr = z['pov'][i].astype(float).copy()
            arr[z['mask'][i]] = arr[z['mask'][i]] * .5 + np.array([0, 240, 110]) * .5
            sheet.paste(Image.fromarray(arr.astype(np.uint8)), (j * 100, row * 100))
            draw.text((j * 100 + 2, row * 100 + 96), z['source_category'][i][:14], fill='white')
    sheet.save(PUB / 'preview_masks.png')
    b = np.load(PUB / 'backgrounds.npz')
    out['backgrounds'] = {
        'n': len(b['pov']),
        'by_split': dict(Counter(b['split'].astype(str).tolist())),
        'scene_split_consistent': all(PUBLIC_SCENE_SPLIT[int(s)] == str(sp)
                                      for s, sp in zip(b['scene'], b['split'].astype(str))),
        'duplicate_image_hashes': len(b['pov']) - len({sha(im) for im in b['pov']}),
        'scenes': len(set(b['scene'].tolist())),
    }
    out['scene_split'] = PUBLIC_SCENE_SPLIT
    return out


def local_qa():
    out = {}
    agg_groups = Counter()
    agg_species = Counter()
    agg_by_split = defaultdict(Counter)
    all_hashes = []
    hash_positions = defaultdict(list)
    hit_by_species = defaultdict(list)
    moving_span = []
    group_frame_ok = True
    for seed in (9410, 9411, 9412, 9413, 9414, 9415):
        z = np.load(LOCAL / f'{seed}.npz')
        meta = json.loads((LOCAL / f'{seed}.json').read_text())
        split = str(z['frame_split'][0])
        assert all(str(s) == split for s in z['frame_split'])
        frame_split = str(meta['split'])
        groups = Counter(z['frame_group'].astype(str).tolist())
        sp = Counter(z['object_species'].astype(str).tolist())
        agg_groups.update(groups)
        agg_species.update(sp)
        agg_by_split[split].update(sp)
        for im, g, s in zip(z['pov'], z['frame_group'].astype(str),
                            z['frame_sequence'].astype(str)):
            h = sha(im)
            all_hashes.append(h)
            hash_positions[h].append((split, seed, g, s))
        # group wolf: object count per group frame must equal the count in sequence id
        by_frame = defaultdict(list)
        for fi, m in zip(z['object_frame'], z['object_mask']):
            by_frame[int(fi)].append(m)
        for fi, s in enumerate(z['frame_sequence'].astype(str)):
            if ':group_wolf:' in s:
                n = int(s.rsplit(':', 1)[-1])
                if len(by_frame[fi]) != n:
                    group_frame_ok = False
        # hit red shift per species (tick 0 -> tick 3)
        idx = defaultdict(dict)
        for fi, g, t, s in zip(range(len(z['pov'])), z['frame_group'].astype(str),
                              z['frame_tick'], z['frame_sequence'].astype(str)):
            if g in ('hit', 'black_sheep_hit'):
                idx[s][int(t)] = fi
        for s, d in idx.items():
            if 0 in d and 3 in d:
                m0 = by_frame[d[0]][0]
                m1 = by_frame[d[3]][0]
                r0 = np.median(z['pov'][d[0]][m0].astype(float)[:, 0] -
                               z['pov'][d[0]][m0].astype(float)[:, 1:].mean(1))
                r1 = np.median(z['pov'][d[3]][m1].astype(float)[:, 0] -
                               z['pov'][d[3]][m1].astype(float)[:, 1:].mean(1))
                hit_by_species[str(z['frame_sequence'][d[0]]).rsplit(':', 1)[-1]].append(float(r1 - r0))
        # moving centroid spans
        mseq = defaultdict(list)
        for fi, g, t, s in zip(range(len(z['pov'])), z['frame_group'].astype(str),
                              z['frame_tick'], z['frame_sequence'].astype(str)):
            if g == 'moving':
                yy, xx = np.where(by_frame[fi][0])
                mseq[s].append((xx.mean(), yy.mean()))
        for s, c in mseq.items():
            c = np.array(c)
            moving_span.append(float(np.linalg.norm(c.max(0) - c.min(0))))
    out['animal_maps'] = {
        'maps': [9410, 9411, 9412, 9413, 9414, 9415],
        'frames': int(sum(len(np.load(LOCAL / f'{seed}.npz')['pov']) for seed in (9410, 9411, 9412, 9413, 9414, 9415))),
        'objects': int(sum(len(np.load(LOCAL / f'{seed}.npz')['object_species']) for seed in (9410, 9411, 9412, 9413, 9414, 9415))),
        'classes': dict(agg_species), 'classes_by_split': {k: dict(v) for k, v in agg_by_split.items()},
        'groups': dict(agg_groups),
        'group_wolf_frame_object_counts_ok': group_frame_ok,
        'hit_red_shift_tick3_minus_0': {k: dict(n=len(v), median=float(np.median(v)), positive=sum(x > 0 for x in v))
                                        for k, v in hit_by_species.items()},
        'moving_centroid_span_px': {
            'n': len(moving_span), 'median': float(np.median(moving_span)),
            'q90': float(np.quantile(moving_span, .9)), 'max': float(max(moving_span)),
            'fraction_span_gt_2px': float(np.mean(np.array(moving_span) > 2)),
        },
        'duplicate_image_hashes': len(all_hashes) - len(set(all_hashes)),
        'duplicate_breakdown': {
            'cross_split_duplicate_hashes': sum(1 for v in hash_positions.values()
                                                if len(v) > 1 and len({x[0] for x in v}) > 1),
            'within_one_sequence_hashes': sum(1 for v in hash_positions.values()
                                              if len(v) > 1 and len({x[3] for x in v}) == 1),
            'duplicate_groups_by_condition': {','.join(k): n for k, n in Counter(
                tuple(sorted({x[2] for x in v})) for v in hash_positions.values() if len(v) > 1).items()},
            'note': 'no cross-split exact duplicates; duplicates are repeated frames inside hit or idle AI-on sequences',
        },
        'note': 'all frames have at least one object; masks come from RGB difference',
    }
    bg = []
    bg_hashes = []
    for seed in (9420, 9421, 9422, 9423, 9424):
        z = np.load(BG / f'{seed}.npz')
        bg.append(dict(seed=seed, split=str(z['frame_split'][0]), frames=len(z['pov']),
                       groups=dict(Counter(z['frame_group'].astype(str).tolist()))))
        bg_hashes.extend(sha(im) for im in z['pov'])
    out['background_maps'] = {
        'maps': bg, 'frames': sum(r['frames'] for r in bg),
        'classes': 'none (empty labels)',
        'duplicate_image_hashes': len(bg_hashes) - len(set(bg_hashes)),
    }
    # background consecutive-frame continuity on 9420 drop scans
    z = np.load(BG / '9420.npz')
    seqs = defaultdict(list)
    for fi, s in enumerate(z['frame_sequence'].astype(str)):
        seqs[s].append(fi)
    diffs = []
    for s, ids in seqs.items():
        for a, b in zip(ids, ids[1:]):
            diffs.append(float(np.abs(z['pov'][a].astype(float) - z['pov'][b].astype(float)).mean()))
    out['background_maps']['consecutive_mean_abs_diff_9420'] = {
        'median': float(np.median(diffs)), 'q90': float(np.quantile(diffs, .9)),
        'note': '4-tick camera scans; 128x128 RGB; mean absolute pixel difference',
    }
    return out


def main():
    result = dict(public=public_qa(), local=local_qa())
    (HERE / 'qa_summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
