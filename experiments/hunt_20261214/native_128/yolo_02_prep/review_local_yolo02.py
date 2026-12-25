"""Label-quality review and contact sheet for the new local YOLO 02 maps."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DATA = HERE / 'local_yolo02'
COLORS = [(0, 240, 120), (255, 200, 60), (70, 180, 255), (255, 90, 150),
          (200, 120, 255), (0, 255, 220), (255, 255, 80), (255, 140, 60)]


def overlay(image, objects):
    arr = image.astype(float).copy()
    for j, (sp, mask) in enumerate(objects):
        c = np.array(COLORS[j % len(COLORS)], float)
        arr[mask] = arr[mask] * .5 + c * .5
    out = Image.fromarray(arr.astype(np.uint8))
    return out


def main(seed):
    z = np.load(DATA / f'{seed}.npz')
    meta = json.loads((DATA / f'{seed}.json').read_text())
    by_frame = defaultdict(list)
    for fi, sp, mask, box in zip(z['object_frame'], z['object_species'], z['object_mask'], z['object_box']):
        by_frame[int(fi)].append((str(sp), mask.astype(bool)))
    seq_of = z['frame_sequence'].astype(str)
    group_of = z['frame_group'].astype(str)
    tick_of = z['frame_tick'].astype(int)
    stats = {
        'frames': int(len(z['pov'])),
        'objects': int(len(z['object_species'])),
        'groups': dict(Counter(group_of.tolist())),
        'frame_without_object': int(sum(not by_frame[i] for i in range(len(z['pov'])))),
        'object_mask_area_quantiles': {},
    }
    areas = np.array([m.sum() for m in z['object_mask']])
    stats['object_mask_area_quantiles'] = {
        'min': int(areas.min()), 'q10': float(np.quantile(areas, .1)),
        'median': float(np.median(areas)), 'q90': float(np.quantile(areas, .9)),
        'max': int(areas.max()),
    }
    # Hit colour evidence: compare tick 0 and tick 1 inside the same target mask.
    hit_red = []
    hit_index = defaultdict(dict)
    for fi in range(len(z['pov'])):
        if group_of[fi] in ('hit', 'black_sheep_hit'):
            seq = seq_of[fi]
            hit_index[seq][tick_of[fi]] = fi
    for seq, d in hit_index.items():
        if 0 in d and 3 in d:
            m0 = by_frame[d[0]][0][1]
            m1 = by_frame[d[3]][0][1]
            im0 = z['pov'][d[0]].astype(float)
            im1 = z['pov'][d[3]].astype(float)
            r0 = np.median(im0[m0][:, 0] - im0[m0][:, 1:].mean(1))
            r1 = np.median(im1[m1][:, 0] - im1[m1][:, 1:].mean(1))
            hit_red.append(float(r1 - r0))
    stats['hit_red_shift_tick3_minus_0'] = {
        'n': len(hit_red),
        'median': float(np.median(hit_red)) if hit_red else None,
        'positive': int(sum(x > 0 for x in hit_red)),
    }
    # Example selection: 6 tiles per row.
    rows = []

    def examples(group, wanted=6, only_tick=None):
        cand = []
        for fi in range(len(z['pov'])):
            if group_of[fi] != group:
                continue
            if only_tick is not None and tick_of[fi] != only_tick:
                continue
            cand.append(fi)
        # One example per distinct object species / other source species.
        seen = set()
        chosen = []
        for fi in cand:
            if group == 'other':
                key = seq_of[fi].rsplit(':', 1)[-1]
            else:
                key = by_frame[fi][0][0] if by_frame[fi] else ''
            if key in seen:
                continue
            seen.add(key)
            chosen.append(fi)
            if len(chosen) == wanted:
                break
        if len(chosen) < wanted:
            for fi in cand:
                if fi not in chosen:
                    chosen.append(fi)
                    if len(chosen) == wanted:
                        break
        return chosen

    for group, title in (('normal_near', 'normal near'), ('normal_far', 'normal far'),
                         ('close', 'close'), ('hit', 'hit (tick 3)'),
                         ('black_sheep', 'black sheep'), ('group_wolf', 'group wolf'),
                         ('other', 'other'), ('moving', 'moving')):
        if group == 'hit':
            fs = examples(group, 6, only_tick=3)
        else:
            fs = examples(group, 6)
        rows.append((title, fs))
    # add a hit progression row for one cow sequence
    hitseqs = [s for s in hit_index if ':hit:cow' in s]
    if hitseqs:
        s = hitseqs[0]
        d = hit_index[s]
        rows.append(('hit progression ' + s, [d[t] for t in (0, 1, 3, 6, 9, 12) if t in d]))
    tile, label_h = 128, 34
    cols = 6
    sheet = Image.new('RGB', (cols * 130, len(rows) * (tile + label_h)), '#162130')
    draw = ImageDraw.Draw(sheet)
    for r, (title, fs) in enumerate(rows):
        y = r * (tile + label_h)
        draw.text((2, y + 2), title, fill='#ffe08a')
        for j, fi in enumerate(fs[:cols]):
            x = j * 130
            im = overlay(z['pov'][fi], by_frame[fi])
            sheet.paste(im, (x, y + 18))
            draw.text((x + 2, y + 18 + tile + 1),
                      f'{seq_of[fi].split(":")[2:]} t={tick_of[fi]}', fill='white')
    path = DATA / f'{seed}_qa.png'
    sheet.save(path)
    (DATA / f'{seed}_qa.json').write_text(json.dumps(stats, indent=2))
    print(seed, json.dumps(stats, indent=2), path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seeds', nargs='*', type=int, default=[9410])
    args = p.parse_args()
    for s in args.seeds:
        main(s)
