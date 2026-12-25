"""Visual QA showing masks AND the stored actual xyxy boxes after the repair."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
LOC = HERE / 'local_yolo02_fixed'
PUB = HERE / 'public6_fixed'
CLASSES = ('cow', 'pig', 'sheep', 'chicken', 'wolf', 'other')
COLORS = [(0, 230, 110), (255, 205, 70), (70, 180, 255), (255, 90, 150),
          (200, 120, 255), (0, 255, 220)]
GROUPS = ('normal_near', 'normal_far', 'close', 'hit', 'black_sheep',
          'black_sheep_hit', 'group_wolf', 'other', 'moving')


def draw_objects(im, objects):
    arr = im.astype(float).copy()
    # Mask overlay first.
    for j, (sp, mask, box) in enumerate(objects):
        c = np.array(COLORS[j % len(COLORS)], float)
        arr[mask] = arr[mask] * .55 + c * .45
    out = Image.fromarray(arr.astype(np.uint8))
    d = ImageDraw.Draw(out)
    for j, (sp, mask, box) in enumerate(objects):
        c = COLORS[j % len(COLORS)]
        x1, y1, x2, y2 = map(int, box)
        d.rectangle((x1, y1, x2 - 1, y2 - 1), outline=c, width=1)
    return out


def local_sheet(seed):
    z = np.load(LOC / f'{seed}.npz')
    by_frame = defaultdict(list)
    for fi, sp, mask, box in zip(z['object_frame'], z['object_species'], z['object_mask'], z['object_box']):
        by_frame[int(fi)].append((str(sp), mask.astype(bool), box.astype(int)))
    group = z['frame_group'].astype(str)
    seq = z['frame_sequence'].astype(str)
    tick = z['frame_tick'].astype(int)
    rows = []
    for g in GROUPS:
        if g == 'hit':
            ids = [i for i in range(len(z['pov'])) if group[i] == g and tick[i] == 3]
        else:
            ids = [i for i in range(len(z['pov'])) if group[i] == g]
        # choose distinct sequences, then fill
        chosen, seen = [], set()
        for i in ids:
            if seq[i] not in seen:
                seen.add(seq[i])
                chosen.append(i)
                if len(chosen) == 6:
                    break
        if len(chosen) < 6:
            for i in ids:
                if i not in chosen:
                    chosen.append(i)
                    if len(chosen) == 6:
                        break
        rows.append((g, chosen))
    tile, lh = 128, 34
    sheet = Image.new('RGB', (6 * 130, len(rows) * (tile + lh)), '#162130')
    d = ImageDraw.Draw(sheet)
    for r, (g, ids) in enumerate(rows):
        y = r * (tile + lh)
        d.text((2, y + 2), f'{seed} {g}  (mask + stored object_box)', fill='#ffe08a')
        for j, fi in enumerate(ids):
            x = j * 130
            sheet.paste(draw_objects(z['pov'][fi], by_frame[fi]), (x, y + 18))
            d.text((x + 2, y + 18 + tile + 1), seq[fi].split(':')[-1] + f' t={tick[fi]}', fill='white')
    sheet.save(LOC / f'{seed}_box_qa.png')


def public_sheet():
    z = np.load(PUB / 'sprites.npz')
    sp = z['species'].astype(str)
    box = z['box']
    cat = z['source_category'].astype(str)
    sheet = Image.new('RGB', (8 * 100, 6 * 100), '#172030')
    d = ImageDraw.Draw(sheet)
    rng = np.random.default_rng(99)
    for row, k in enumerate(CLASSES):
        ids = np.flatnonzero(sp == k)
        if k == 'other':
            cats = sorted(set(cat[ids].tolist()))
            chosen = []
            for c in cats[:8]:
                pool = ids[cat[ids] == c]
                chosen.append(int(pool[rng.integers(len(pool))]))
        else:
            chosen = [int(i) for i in ids[np.linspace(0, len(ids) - 1, min(8, len(ids)), dtype=int)]]
        for j, i in enumerate(chosen):
            arr = z['pov'][i].astype(float).copy()
            arr[z['mask'][i]] = arr[z['mask'][i]] * .55 + np.array([0, 230, 110]) * .45
            tile = Image.fromarray(arr.astype(np.uint8))
            dr = ImageDraw.Draw(tile)
            x1, y1, x2, y2 = map(int, box[i])
            dr.rectangle((x1, y1, x2 - 1, y2 - 1), outline=(255, 205, 70), width=1)
            sheet.paste(tile, (j * 100, row * 100))
            d.text((j * 100 + 2, row * 100 + 96), cat[i][:14], fill='white')
    sheet.save(PUB / 'box_qa.png')


if __name__ == '__main__':
    for seed in (9410, 9411, 9412, 9413, 9414, 9415):
        local_sheet(seed)
    public_sheet()
    print('wrote box QA')
