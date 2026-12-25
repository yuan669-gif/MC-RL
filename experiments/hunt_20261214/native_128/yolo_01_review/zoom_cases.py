"""Render selected replay frames larger for manual attribution."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import CLASSES, CUT, NATIVE  # noqa: E402

CASES = {
    ('04', '401'): [604, 620, 632, 660, 840, 844, 864, 868, 884, 900],
    ('04', '47'): [904, 908, 912, 928, 940, 944, 948, 960, 964, 980, 996, 1008],
    ('04', '11'): [196, 212, 352],
    ('05', '607'): [592, 596, 600, 604, 608, 612],
    ('05', '211'): [88, 200, 220, 252, 300, 740],
    ('05', '11'): [536, 864, 868, 872, 876, 880, 884, 900, 904, 936, 940, 944, 960, 968, 972],
}


def main():
    records = {}
    for rec in map(json.loads, (HERE / 'course_selected_candidates.jsonl').open()):
        records[(rec['run'], str(rec['seed']), rec['tick'])] = rec
    rows = {}
    for r in csv.DictReader((HERE / 'course_frames_04_05.csv').open()):
        rows[(r['run'], r['seed'], int(r['tick']))] = r
    for (run, seed), ticks in CASES.items():
        with np.load(NATIVE / f'course_hunt_{run}' / seed / 'frames.npz') as z:
            frames = dict(zip([int(t) for t in z['ticks']], z['frames']))
        tile, label_h = 320, 44
        cols = 4
        n = (len(ticks) + cols - 1) // cols
        out = Image.new('RGB', (cols * tile, n * (tile + label_h)), '#14202c')
        draw = ImageDraw.Draw(out)
        for j, tick in enumerate(ticks):
            x, y = (j % cols) * tile, (j // cols) * (tile + label_h)
            out.paste(Image.fromarray(frames[tick]).resize((tile, tile), Image.NEAREST), (x, y))
            scale = tile / 128
            draw.line((x + 64 * scale - 6, y + 64 * scale, x + 64 * scale + 6, y + 64 * scale), fill='white')
            draw.line((x + 64 * scale, y + 64 * scale - 6, x + 64 * scale, y + 64 * scale + 6), fill='white')
            rec = records[(run, seed, tick)]
            prey_seen = 0
            for b in rec['yolo']['post']:
                if b[4] < .15:
                    continue
                kind = int(b[5])
                if kind < 3:
                    color = '#ff4b4b' if prey_seen == 0 else '#ffe04b'
                    if b[4] < CUT:
                        color = '#ff9a45' if prey_seen == 0 else '#d8c95a'
                    prey_seen += 1
                else:
                    color = '#57e6ff'
                draw.rectangle((x + b[0] * scale, y + b[1] * scale, x + b[2] * scale, y + b[3] * scale),
                               outline=color, width=2)
                draw.text((x + b[0] * scale + 1, y + b[1] * scale + 1), f'{b[4]:.2f}', fill=color)
            r = rows[(run, seed, tick)]
            draw.text((x + 2, y + tile + 2),
                      f'R{run} {seed} t={tick} old={r["old_pred"]} {float(r["old_score"]):.2f} '
                      f'life={r["old_life"]}', fill='white')
            draw.text((x + 2, y + tile + 20),
                      f'YOLO {r["yolo_top_kind"]} {float(r["yolo_top_score"]):.2f} '
                      f'n>=.4={r["yolo_n_prey_ge_cut"]} nearC={r["yolo_nearest_prey_contains_center"]}',
                      fill='#ffbd6b')
        out.save(HERE / f'zoom_{run}_{seed}.png')
        print(run, seed, len(ticks))


if __name__ == '__main__':
    main()
