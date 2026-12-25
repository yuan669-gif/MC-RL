"""Offline prediction overlays and timing for saved RGB frames."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .detector import WoodDetector


def iter_images(paths):
    for p in paths:
        p = Path(p)
        if p.is_dir():
            yield from sorted(p.glob('*.png'))
            yield from sorted(p.glob('*.jpg'))
        elif p.is_file():
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--images', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--threshold', type=float, default=None)
    ap.add_argument('--max-images', type=int, default=None)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detector = WoodDetector(args.weights, device=args.device,
                            **({'threshold': args.threshold} if args.threshold is not None else {}))
    paths = list(iter_images(args.images))
    if args.max_images:
        paths = paths[:args.max_images]
    rows = []
    tiles = []
    times = []
    for p in paths:
        rgb = np.asarray(Image.open(p).convert('RGB'))
        if rgb.shape[:2] != (128, 128):
            rgb = np.asarray(Image.open(p).convert('RGB').resize((128, 128)))
        t0 = time.perf_counter()
        det = detector.detect(rgb)
        times.append((time.perf_counter() - t0) * 1000.0)
        rows.append(dict(image=str(p), detections=det))
        im = Image.fromarray(rgb.copy())
        dr = ImageDraw.Draw(im)
        for d in det:
            x1, y1, x2, y2 = d['xyxy']
            dr.rectangle([float(x1), float(y1), float(x2), float(y2)], outline=(255, 0, 0), width=1)
            dr.text((float(x1), max(0, float(y1) - 8)), f'{d["kind"]} {d["score"]:.2f}', fill=(255, 240, 0))
        tiles.append(im)
    (args.out / 'predictions.json').write_text(json.dumps(rows, indent=2))
    if tiles:
        cols = min(5, len(tiles))
        rows_n = (len(tiles) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * 128, rows_n * 128), (20, 20, 20))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % cols) * 128, (i // cols) * 128))
        sheet.save(args.out / 'predictions.png')
    if times:
        print(json.dumps(dict(images=len(rows), p50_ms=float(np.percentile(times, 50)),
                              p95_ms=float(np.percentile(times, 95)),
                              detections=sum(len(r['detections']) for r in rows)), indent=2))


if __name__ == '__main__':
    main()
