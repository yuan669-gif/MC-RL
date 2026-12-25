"""Render a few validation frames with the target mask overlaid (diagnostic only)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HUNT, box  # noqa: E402
sys.path.insert(0, str(HUNT))
from yolo_data import TEST, local  # noqa: E402

OUT = HERE
rows = {
    (r['seed'], r['index']): r
    for r in map(json.loads, (OUT / 'holdout_candidates.jsonl').open())
}
items = list(local(TEST))
fails = list(csv.DictReader((OUT / 'sheep_failures.csv').open()))

picks = [(9030, 82), (9030, 147), (9030, 148)]
for seed in (9030, 9031):
    for band in ('red_phase', 'moving', 'near', 'far'):
        for r in fails:
            if int(r['seed']) == seed and r['band'] == band:
                picks.append((seed, int(r['index'])))
                break
picks = list(dict.fromkeys(picks))

tile, label_h = 384, 44
out = Image.new('RGB', (2 * tile, ((len(picks) + 1) // 2) * (tile + label_h)), '#15212e')
draw = ImageDraw.Draw(out)
for j, (seed, index) in enumerate(picks):
    r = rows[(seed, index)]
    im, mask = items[index][0], items[index][1]
    x, y = (j % 2) * tile, (j // 2) * (tile + label_h)
    pic = Image.fromarray(im).resize((tile, tile), Image.NEAREST)
    out.paste(pic, (x, y))
    if mask is not None:
        arr = np.asarray(pic).copy()
        m = np.kron(mask, np.ones((3, 3), bool))
        arr[m] = (arr[m] * 0.45 + np.array([0, 255, 80]) * 0.55).astype(np.uint8)
        out.paste(Image.fromarray(arr), (x, y))
    scale = tile / 128
    for b in r['post']:
        kind = int(b[5])
        color = '#ff4b4b' if kind < 3 else '#57e6ff'
        draw.rectangle((x + b[0] * scale, y + b[1] * scale, x + b[2] * scale, y + b[3] * scale),
                       outline=color, width=2)
        if b[4] >= .4:
            draw.text((x + b[0] * scale + 2, y + b[1] * scale + 2), f'{kind:.0f}:{b[4]:.2f}', fill=color)
    if r['mask_box']:
        b = r['mask_box']
        draw.rectangle((x + b[0] * scale, y + b[1] * scale, x + b[2] * scale, y + b[3] * scale),
                       outline='white', width=1)
    draw.text((x + 2, y + tile + 2),
              f"{seed} {r['band']} {r['truth']} idx={index} old={r['old_kind']} {r['old_score']:.2f}",
              fill='white')
    draw.text((x + 2, y + tile + 20),
              f"YOLO {r['top_kind']} {r['top_score']:.2f} {r['primary']} "
              f"toploc={r['top_localized']} any={r['any_box_localized']}", fill='#ffbd6b')
out.save(OUT / 'example_frames.png')
print(picks)
