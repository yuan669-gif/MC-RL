"""Teacher-geometry labels, QA overlays and simple manual review helpers.

The primary labels are exact projections of visible Minecraft log blocks.  They
are not detector proposals.  ``--qa`` renders saved boxes on every image;
``--manual`` is a small OpenCV reviewer for correction when a human wants to
edit an annotation file.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import CLASSES, DATA_ROOT, IMAGE_SIZE, SPLIT_SEEDS
from .geometry import trunk_boxes


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def auto_rows(raw_root=DATA_ROOT):
    raw_root = Path(raw_root)
    rows = []
    for meta_path in sorted((raw_root / 'raw').glob('*.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        seed = int(meta['seed'])
        split = meta['split']
        z = np.load(meta_path.with_suffix('.npz'))
        grids = z['grid']
        offsets = z['grid_offset']
        states = z['state']
        for i, frame in enumerate(meta['frames']):
            yaw, pitch = float(states[i, 0]), float(states[i, 1])
            boxes = trunk_boxes(grids[i], offsets[i], yaw, pitch, image_size=IMAGE_SIZE)
            objects = [dict(kind='trunk', xyxy=[int(round(v)) for v in b['xyxy']])
                       for b in boxes]
            rows.append(dict(id=frame['id'], seed=seed, episode=int(meta.get('episode', 0)),
                             tick=int(frame['tick']), split=split, image=frame['image'],
                             review='teacher_geometry', objects=objects,
                             source='Minecraft 1.11.2 / MineRL 0.4.4',
                             teacher='log grid + yaw/pitch + occlusion'))
    rows.sort(key=lambda r: (r['split'], r['seed'], r['tick'], r['id']))
    return rows


def qa_overlays(rows, raw_root=DATA_ROOT, out_dir=None, split=None, max_images=None, columns=8):
    raw_root = Path(raw_root)
    out_dir = Path(out_dir) if out_dir else raw_root / 'qa'
    out_dir.mkdir(parents=True, exist_ok=True)
    picked = [r for r in rows if split is None or r['split'] == split]
    if max_images:
        picked = picked[:max_images]
    tiles = []
    for row in picked:
        image = Image.open(raw_root / row['image']).convert('RGB')
        dr = ImageDraw.Draw(image)
        for obj in row['objects']:
            dr.rectangle([int(v) for v in obj['xyxy']], outline=(255, 0, 0), width=1)
        tiles.append((row['id'], image))
    if not tiles:
        return []
    tile_size = tiles[0][1].size
    rows_n = (len(tiles) + columns - 1) // columns
    sheet = Image.new('RGB', (columns * tile_size[0], rows_n * tile_size[1]), (30, 30, 30))
    for i, (_, image) in enumerate(tiles):
        sheet.paste(image, ((i % columns) * tile_size[0], (i // columns) * tile_size[1]))
    path = out_dir / (f'contact_{split or "all"}.png')
    sheet.save(path)
    return [path]


def export_yolo(rows, out_dir):
    """Export only labels that have a normalized 128px image size."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels_dir = out / 'labels'
    labels_dir.mkdir(exist_ok=True)
    for row in rows:
        name = Path(row['image']).stem
        lines = []
        for obj in row['objects']:
            x1, y1, x2, y2 = [float(v) for v in obj['xyxy']]
            x1, x2 = max(0.0, x1), min(float(IMAGE_SIZE), x2)
            y1, y2 = max(0.0, y1), min(float(IMAGE_SIZE), y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cls = CLASSES.index(obj['kind'])
            lines.append(f'{cls} {(x1 + x2) / 2 / IMAGE_SIZE:.6f} {(y1 + y2) / 2 / IMAGE_SIZE:.6f} '
                         f'{(x2 - x1) / IMAGE_SIZE:.6f} {(y2 - y1) / IMAGE_SIZE:.6f}')
        (labels_dir / f'{name}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
    (out / 'classes.txt').write_text('\n'.join(CLASSES) + '\n')
    return labels_dir


def manual_review(annotation_path, images_root, start=0):
    """Minimal OpenCV reviewer: n/p next, a add box, d delete last, s save, q quit."""
    import cv2
    rows = read_jsonl(annotation_path)
    index = int(start)
    while rows and index < len(rows):
        row = rows[index]
        image = cv2.imread(str(Path(images_root) / row['image']))
        if image is None:
            index += 1
            continue
        h, w = image.shape[:2]
        scale = max(1.0, 640.0 / max(h, w))
        shown = cv2.resize(image, (int(w * scale), int(h * scale)))
        print(f'{index+1}/{len(rows)} {row["id"]} review={row.get("review")} '
              f'objects={len(row.get("objects", []))}')
        while True:
            canvas = shown.copy()
            for obj in row.get('objects', []):
                x1, y1, x2, y2 = [int(float(v) * scale) for v in obj['xyxy']]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.imshow('woodvision annotation (n/p/a/d/s/q)', canvas)
            key = cv2.waitKey(0) & 0xff
            if key == ord('q'):
                cv2.destroyAllWindows()
                return
            if key == ord('s'):
                write_jsonl(annotation_path, rows)
                break
            if key == ord('n'):
                index += 1
                break
            if key == ord('p'):
                index = max(0, index - 1)
                break
            if key == ord('d') and row.get('objects'):
                row['objects'].pop()
                break
            if key == ord('a'):
                rect = cv2.selectROI('drag a box', shown, False)
                x1, y1, rw, rh = [int(v / scale) for v in rect]
                if rw > 0 and rh > 0:
                    row.setdefault('objects', []).append(
                        dict(kind='trunk', xyxy=[x1, y1, x1 + rw, y1 + rh]))
                    row['review'] = 'manual_reviewed'
                break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=None,
                    help='dataset root; annotations.jsonl is read/written there')
    ap.add_argument('--raw', type=Path, default=None, help='legacy alias for --data')
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--qa', action='store_true')
    ap.add_argument('--split', choices=('train', 'cal', 'test', 'closed_loop'))
    ap.add_argument('--max-images', type=int)
    ap.add_argument('--export-yolo', type=Path)
    ap.add_argument('--manual', action='store_true')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--images-root', type=Path, default=None)
    args = ap.parse_args()
    data = args.data or args.raw or DATA_ROOT
    out = args.out or (data / 'annotations.jsonl')
    rows = auto_rows(data)
    write_jsonl(out, rows)
    print(f'wrote {len(rows)} rows to {out}')
    if args.qa:
        print(qa_overlays(rows, data, split=args.split, max_images=args.max_images))
    if args.export_yolo:
        print(export_yolo(rows, args.export_yolo))
    if args.manual:
        manual_review(out, args.images_root or data, args.start)


if __name__ == '__main__':
    main()
