"""QA strip for continuous hard-background scans."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DATA = HERE / 'local_yolo02_bg'
BANDS = ('drop', 'level', 'flower', 'birch', 'stone', 'hill')


def main():
    # use test map 9423 as the visual example
    seed = 9423
    z = np.load(DATA / f'{seed}.npz')
    seqs = defaultdict(list)
    for fi, s in enumerate(z['frame_sequence'].astype(str)):
        seqs[s].append(fi)
    by_band = defaultdict(list)
    for s, ids in seqs.items():
        by_band[s.split(':')[-1]].append((s, ids))
    tile = 128
    rows = []
    for band in BANDS:
        for s, ids in by_band[band][:2]:
            rows.append((s, ids))
    sheet = Image.new('RGB', (4 * (tile + 6), len(rows) * (tile + 26)), '#162130')
    draw = ImageDraw.Draw(sheet)
    for r, (s, ids) in enumerate(rows):
        y = r * (tile + 26)
        draw.text((2, y + 2), s, fill='white')
        for j in range(4):
            fi = ids[int(round(j * (len(ids) - 1) / 3))]
            sheet.paste(Image.fromarray(z['pov'][fi]), (j * (tile + 6), y + 16))
        # consecutive frame statistics for this scan
        diffs = [float(np.abs(z['pov'][a].astype(float) - z['pov'][b].astype(float)).mean())
                 for a, b in zip(ids, ids[1:])]
        draw.text((2, y + 16 + tile + 1),
                  f"consecutive MAE median {np.median(diffs):.1f}", fill='#ffca7a')
    sheet.save(DATA / f'{seed}_qa.png')
    print('saved', DATA / f'{seed}_qa.png', 'rows', len(rows))


if __name__ == '__main__':
    main()
