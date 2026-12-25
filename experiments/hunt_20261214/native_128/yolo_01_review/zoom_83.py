"""Enlarge the 83 wolf encounter frames for visual species verification."""
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import HUNT, NATIVE  # noqa: E402

ticks = [480, 492, 496, 504, 508, 512, 520, 568, 588, 600, 612]
rows = {
    int(r['tick']): r
    for r in csv.DictReader((HERE / 'course_frames_04_05.csv').open())
    if r['run'] == '05' and r['seed'] == '83'
}
selected = {}
for rec in map(json.loads, (HERE / 'course_selected_candidates.jsonl').open()):
    if rec['run'] == '05' and rec['seed'] == 83:
        selected[int(rec['tick'])] = rec
with __import__('numpy').load(NATIVE / 'course_hunt_05' / '83' / 'frames.npz') as z:
    frames = dict(zip([int(t) for t in z['ticks']], z['frames']))

tile, label_h = 384, 44
cols = 3
out = Image.new('RGB', (cols * tile, 3 * (tile + label_h)), '#14202c')
draw = ImageDraw.Draw(out)
for j, tick in enumerate(ticks):
    rec = rows[tick]
    item = selected[tick]
    x, y = (j % cols) * tile, (j // cols) * (tile + label_h)
    out.paste(Image.fromarray(frames[tick]).resize((tile, tile), Image.NEAREST), (x, y))
    scale = tile / 128
    draw.line((x + 64 * scale - 6, y + 64 * scale, x + 64 * scale + 6, y + 64 * scale), fill='white')
    draw.line((x + 64 * scale, y + 64 * scale - 6, x + 64 * scale, y + 64 * scale + 6), fill='white')
    prey_seen = 0
    for b in item['yolo']['post']:
        if b[4] < .15:
            continue
        kind = int(b[5])
        if kind < 3:
            color = '#ff4b4b' if prey_seen == 0 else '#ffe04b'
            if b[4] < .4:
                color = '#ff9a45'
            prey_seen += 1
        else:
            color = '#57e6ff'
        draw.rectangle((x + b[0] * scale, y + b[1] * scale, x + b[2] * scale, y + b[3] * scale),
                       outline=color, width=2)
        draw.text((x + b[0] * scale + 1, y + b[1] * scale + 1),
                  f'{b[4]:.2f}', fill=color)
    draw.text((x + 2, y + tile + 2),
              f't={tick} old={rec["old_pred"]} {float(rec["old_score"]):.2f} life={rec["old_life"]}',
              fill='white')
    draw.text((x + 2, y + tile + 20),
              f'YOLO {rec["yolo_top_kind"]} {float(rec["yolo_top_score"]):.2f} '
              f'n>=.4={rec["yolo_n_prey_ge_cut"]} center={rec["yolo_top_contains_center"]}', fill='#ffbd6b')
out.save(HERE / 'zoom_05_83.png')
print('saved', HERE / 'zoom_05_83.png')
