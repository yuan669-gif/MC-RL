"""Recheck the 5 'top_localized=False' sheep failures in the previous report."""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_scoring import CLASSES, TEST, center, overlaps, seed_frames, box  # noqa: E402


def main():
    records = pickle.load((HERE / 'test_records.pkl').open('rb'))
    frames = {}
    for seed in TEST:
        s = seed_frames(seed)
        frames[seed] = s
    bad = []
    for r in records:
        if r['species'] != 'sheep':
            continue
        c = r['cands1'][0] if r['cands1'] else None
        if c is None:
            continue
        x, y = center(c['box'])
        loc = overlaps(r['mask'], x, y)
        if not loc:
            bad.append((r, c))
    print('non-localized top boxes', len(bad))
    rows = []
    for r, c in bad:
        s = frames[r['seed']]
        rows.append(dict(
            seed=r['seed'], index=r['index'], tick=r['tick'], pose=r['pose'], group=r['group'],
            truth_species=r['species'], top_kind=CLASSES[c['all_kind']],
            top_score=c['score'], top_box=[round(v, 2) for v in c['box']],
            mask_box=box(r['mask']), any_box_localized=False, top_localized=False,
        ))
    with (HERE / 'localization_errors_5.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tile, label_h, cols = 256, 40, 5
    out = Image.new('RGB', (cols * tile, (len(bad) + cols - 1) // cols * (tile + label_h)), '#14202c')
    draw = ImageDraw.Draw(out)
    for j, (r, c) in enumerate(bad):
        s = frames[r['seed']]
        im = s['images'][r['index']]
        mask = set()
        ys, xs = np.where(r['mask'])
        x0, y0 = (j % cols) * tile, (j // cols) * (tile + label_h)
        out.paste(Image.fromarray(im).resize((tile, tile), Image.NEAREST), (x0, y0))
        sc = tile / 128
        # target mask in green
        arr = np.asarray(Image.fromarray(im).resize((tile, tile), Image.NEAREST)).copy()
        m = np.kron(r['mask'], np.ones((2, 2), bool))
        arr[m] = (arr[m] * 0.45 + np.array([0, 255, 80]) * 0.55).astype(np.uint8)
        out.paste(Image.fromarray(arr), (x0, y0))
        # top box red and GT bbox white
        b = c['box']
        draw.rectangle((x0 + b[0] * sc, y0 + b[1] * sc, x0 + b[2] * sc, y0 + b[3] * sc),
                       outline='#ff4b4b', width=2)
        mb = box(r['mask'])
        draw.rectangle((x0 + mb[0] * sc, y0 + mb[1] * sc, x0 + mb[2] * sc, y0 + mb[3] * sc),
                       outline='white', width=1)
        draw.text((x0 + 2, y0 + tile + 2),
                  f"{r['seed']} idx={r['index']} {r['group']} "
                  f"top={CLASSES[c['all_kind']]} {c['score']:.3f} loc=False", fill='white')
        draw.text((x0 + 2, y0 + tile + 20),
                  f"mask box={mb} score<0.40={c['score'] < .40}", fill='#ffbd6b')
    out.save(HERE / 'localization_errors_5.png')
    print('wrote', HERE / 'localization_errors_5.png')


if __name__ == '__main__':
    main()
