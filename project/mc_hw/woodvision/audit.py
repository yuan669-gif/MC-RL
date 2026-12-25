"""Strict on-disk audit for the wood detector dataset."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .config import CLASSES, COURSE_SEEDS, DATA_ROOT, IMAGE_SIZE, SEED_TO_SPLIT, SPLIT_SEEDS
from .dataset import ACCEPTED_REVIEW, read_jsonl


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def audit(data_root=DATA_ROOT, strict=False, out=None, annotations=None):
    data_root = Path(data_root)
    out = Path(out) if out else data_root / 'reports'
    out.mkdir(parents=True, exist_ok=True)
    ann = Path(annotations) if annotations else data_root / 'annotations.jsonl'
    rows = read_jsonl(ann)
    errors = []
    warnings = []
    ids = set()
    hashes = {}
    seed_splits = defaultdict(set)
    per_image_boxes = {}
    seen_images = set()
    for row in rows:
        rid = row.get('id')
        if rid in ids:
            errors.append(f'duplicate id {rid}')
        ids.add(rid)
        seed = int(row.get('seed'))
        if seed in COURSE_SEEDS:
            errors.append(f'course seed {seed} in id {rid}')
        expected = SEED_TO_SPLIT.get(seed)
        if expected != row.get('split'):
            errors.append(f'{rid}: seed {seed} split {row.get("split")} expected {expected}')
        seed_splits[seed].add(row.get('split'))
        if row.get('review') not in ACCEPTED_REVIEW:
            msg = f'{rid}: review={row.get("review")} is not accepted for training'
            (errors if strict else warnings).append(msg)
        img_path = data_root / row.get('image', '')
        if not img_path.is_file():
            errors.append(f'{rid}: missing image {row.get("image")}')
            continue
        seen_images.add(img_path.resolve())
        try:
            with Image.open(img_path) as im:
                if im.size != (IMAGE_SIZE, IMAGE_SIZE):
                    errors.append(f'{rid}: image size {im.size}, expected {(IMAGE_SIZE, IMAGE_SIZE)}')
                if im.mode != 'RGB':
                    errors.append(f'{rid}: image mode {im.mode}, expected RGB')
        except Exception as exc:
            errors.append(f'{rid}: unreadable image {exc}')
        h = sha256_file(img_path)
        if h in hashes and hashes[h] != rid:
            other = hashes[h]
            other_row = next((r for r in rows if r.get('id') == other), {})
            msg = f'duplicate image content {rid} == {other}'
            if other_row.get('split') != row.get('split'):
                errors.append(msg + ' across splits')
            else:
                warnings.append(msg + ' within split')
        hashes[h] = rid
        boxes = []
        for obj in row.get('objects', []):
            if obj.get('kind') not in CLASSES:
                errors.append(f'{rid}: unknown kind {obj.get("kind")}')
                continue
            box = obj.get('xyxy')
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                errors.append(f'{rid}: malformed xyxy {box}')
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            if not (0 <= x1 < x2 <= IMAGE_SIZE and 0 <= y1 < y2 <= IMAGE_SIZE):
                errors.append(f'{rid}: illegal box {box}')
            boxes.append([x1, y1, x2, y2])
        per_image_boxes[rid] = len(boxes)
        if not row.get('objects') and row.get('review') in {'verified', 'manual_reviewed'}:
            pass
    # split/map isolation
    for seed, splits in seed_splits.items():
        if len(splits) > 1:
            errors.append(f'seed {seed} appears in multiple splits {sorted(splits)}')
    # orphan images and unexpected image dirs
    all_images = {p.resolve() for p in (data_root / 'images').rglob('*') if p.is_file()} if (data_root / 'images').is_dir() else set()
    for p in sorted(all_images - seen_images):
        errors.append(f'orphan image {p.relative_to(data_root)}')
    # split-level summaries
    summary = {}
    for split in SPLIT_SEEDS:
        srows = [r for r in rows if r.get('split') == split]
        if not srows:
            continue
        negatives = sum(1 for r in srows if not r.get('objects'))
        objs = sum(len(r.get('objects', [])) for r in srows)
        summary[split] = dict(images=len(srows), objects=objs, negative_images=negatives,
                              negative_fraction=(negatives / len(srows)) if srows else None,
                              maps=sorted(set(int(r['seed']) for r in srows)))
    # manifest per map
    manifest = []
    for split, seeds in SPLIT_SEEDS.items():
        for seed in seeds:
            srows = sorted((r for r in rows if r.get('split') == split and int(r['seed']) == seed),
                           key=lambda r: r['id'])
            if not srows:
                continue
            image_hashes = []
            for r in srows:
                p = data_root / r['image']
                if p.is_file():
                    image_hashes.append(sha256_file(p))
            manifest.append(dict(split=split, seed=seed, sequence='single native scan',
                                 source='Minecraft 1.11.2 / MineRL 0.4.4', images=len(srows),
                                 objects=sum(len(r.get('objects', [])) for r in srows),
                                 negative_images=sum(1 for r in srows if not r.get('objects')),
                                 image_hashes_sha256=hashlib.sha256(
                                     '\n'.join(sorted(image_hashes)).encode()).hexdigest()))
    manifest_path = out / 'split_manifest.csv'
    with manifest_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0].keys()) if manifest else
                                ['split', 'seed', 'sequence', 'source', 'images', 'objects',
                                 'negative_images', 'image_hashes_sha256'])
        writer.writeheader()
        writer.writerows(manifest)
    result = dict(ok=not errors, errors=errors, warnings=warnings, splits=summary,
                  images=len(rows), annotation_sha256=sha256_file(ann),
                  total_objects=sum(len(r.get('objects', [])) for r in rows),
                  manifest=manifest, strict=bool(strict),
                  label_source='teacher geometry, not hand-drawn; review field records provenance')
    (out / 'audit.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors and strict:
        raise SystemExit(1)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=DATA_ROOT)
    ap.add_argument('--strict', action='store_true')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--annotations', type=Path)
    args = ap.parse_args()
    audit(args.data, args.strict, args.out, args.annotations)


if __name__ == '__main__':
    main()
